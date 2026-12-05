"""Stage 6/7: unsupervised domain adaptation (EA, CORAL) with CSP + LDA on BCI IV-2a.

Protocol (decisions D05-D07, D13): leave-one-subject-out.
  source  = Session T of the other subjects (labels allowed)
  adapt   = Session T of the target subject, WITHOUT labels (X and the rejected
            flag only; the label array is never read)
  test    = Session E of the target subject; labels only for final scoring.
Strategies, all run on exactly the same folds and test trials:
  none  : no adaptation (same as the zero-shot baseline, used as a check)
  ea    : Euclidean Alignment per subject (reference from that subject's own T)
  coral : CORAL on CSP log-variance features, one transform per source subject

The target's adaptation set keeps ALL four classes (the class of an unlabeled
trial is unknown), so every reference/covariance is computed on all non-rejected
trials of the session, for source and target alike. Only the LDA/CSP training
set and the test set are restricted to left/right hand.

Run from the project root:
    python -m src.uda_csp_lda
    python -m src.uda_csp_lda --subjects 1 2 3
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score

from src import adaptation
from src.csp_lda_baseline import (
    BINARY_CLASSES,
    LABEL_DIR,
    PROCESSED_DIR,
    SUBJECTS,
    _load_and_validate,
    make_pipeline,
    make_trial_mask,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage6_uda_csp_lda"
STRATEGIES = ("none", "ea", "coral")
CORAL_REG = 0.1  # fixed in advance, never tuned
N_COMPONENTS = 4


def load_unlabeled(stem: str, processed_dir: Path) -> dict:
    """Load X and the rejected flag of a session. Class labels are NOT read."""
    with np.load(Path(processed_dir) / f"{stem}.npz") as saved:
        session = {k: saved[k] for k in ("X", "rejected", "ch_names", "sfreq")}
    X = np.asarray(session["X"])
    if X.ndim != 3 or X.shape[1:] != (22, 500):
        raise ValueError(f"{stem}: expected X shape (trials, 22, 500), got {X.shape}")
    if X.shape[0] != np.asarray(session["rejected"]).size:
        raise ValueError(f"{stem}: X and rejected sizes differ")
    if float(session["sfreq"]) != 250.0 or not np.isfinite(X).all():
        raise ValueError(f"{stem}: bad sampling rate or non-finite values")
    return session


def adaptation_mask(rejected: np.ndarray, rejected_policy: str) -> np.ndarray:
    """Trials used for references/covariances: all classes, rejected per policy.

    Depends only on the rejected flag, never on class labels.
    """
    if rejected_policy not in {"exclude", "include"}:
        raise ValueError("rejected_policy must be 'exclude' or 'include'")
    rejected = np.asarray(rejected, dtype=bool)
    return ~rejected if rejected_policy == "exclude" else np.ones_like(rejected)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def _predict_none(X_train, y_train, X_test, reg):
    model = make_pipeline(n_components=N_COMPONENTS, reg=reg).fit(X_train, y_train)
    return model.predict(X_test)


def _predict_ea(sources, target_unlabeled, X_test, y_train_parts, reg, policy):
    aligned = []
    for session, mask_bin in sources:
        ref = adaptation.euclidean_reference(
            session["X"][adaptation_mask(session["rejected"], policy)]
        )
        aligned.append(adaptation.euclidean_align(session["X"][mask_bin], ref))
    ref_t = adaptation.euclidean_reference(
        target_unlabeled["X"][adaptation_mask(target_unlabeled["rejected"], policy)]
    )
    model = make_pipeline(n_components=N_COMPONENTS, reg=reg)
    model.fit(np.concatenate(aligned), np.concatenate(y_train_parts))
    diagnostics = {"ea_target_ref_cond": float(np.linalg.cond(ref_t))}
    return model.predict(adaptation.euclidean_align(X_test, ref_t)), diagnostics


def _predict_coral(sources, target_unlabeled, X_test, y_train_parts, reg, policy):
    X_train = np.concatenate([s["X"][m] for s, m in sources])
    csp = make_pipeline(n_components=N_COMPONENTS, reg=reg).named_steps["csp"]
    csp.fit(X_train, np.concatenate(y_train_parts))

    F_target = csp.transform(
        target_unlabeled["X"][adaptation_mask(target_unlabeled["rejected"], policy)]
    )
    aligned = []
    for session, mask_bin in sources:
        F_all = csp.transform(session["X"][adaptation_mask(session["rejected"], policy)])
        A = adaptation.coral_matrix(F_all, F_target, reg=CORAL_REG)
        aligned.append(csp.transform(session["X"][mask_bin]) @ A)
    lda = LinearDiscriminantAnalysis().fit(np.concatenate(aligned), np.concatenate(y_train_parts))
    return lda.predict(csp.transform(X_test)), {}


def run_uda_loso(
    *,
    processed_dir: str | Path = PROCESSED_DIR,
    label_dir: str | Path = LABEL_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    subjects: Iterable[int] = SUBJECTS,
    rejected_policy: str = "exclude",
    reg: str | None = None,
    strategies: Iterable[str] = STRATEGIES,
) -> tuple[list[dict], dict]:
    strategies = tuple(strategies)
    if not set(strategies) <= set(STRATEGIES):
        raise ValueError(f"strategies must be a subset of {STRATEGIES}")
    subjects = tuple(int(s) for s in subjects)
    if len(subjects) < 3 or len(set(subjects)) != len(subjects):
        raise ValueError("Provide at least three unique subjects")
    if any(s not in SUBJECTS for s in subjects):
        raise ValueError("Subject IDs must be in 1..9")
    processed_dir, label_dir, output_dir = Path(processed_dir), Path(label_dir), Path(output_dir)

    rows: list[dict] = []
    for target in subjects:
        sources, y_train_parts = [], []
        reference_channels = None
        for source in subjects:
            if source == target:
                continue
            stem = f"A{source:02d}T"
            session = _load_and_validate(stem, processed_dir, label_dir)
            names = [str(c) for c in session["ch_names"].tolist()]
            reference_channels = reference_channels or names
            if names != reference_channels:
                raise ValueError(f"Channel names/order mismatch at {stem}")
            mask_bin = make_trial_mask(session, rejected_policy=rejected_policy)
            sources.append((session, mask_bin))
            y_train_parts.append(np.asarray(session["y"])[mask_bin])

        # Target T: unlabeled (no label array is ever loaded).
        target_unlabeled = load_unlabeled(f"A{target:02d}T", processed_dir)
        # Target E: labels only for the final test mask and the final score.
        test_session = _load_and_validate(f"A{target:02d}E", processed_dir, label_dir)
        for stem, names in (
            (f"A{target:02d}T", target_unlabeled["ch_names"]),
            (f"A{target:02d}E", test_session["ch_names"]),
        ):
            if [str(c) for c in names.tolist()] != reference_channels:
                raise ValueError(f"Channel names/order mismatch at {stem}")
        test_mask = make_trial_mask(test_session, rejected_policy=rejected_policy)
        X_test = np.asarray(test_session["X"])[test_mask]
        y_test = np.asarray(test_session["y"])[test_mask]
        y_train = np.concatenate(y_train_parts)
        if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
            raise ValueError(f"Fold A{target:02d}: both classes are needed in train and test")
        n_adapt = int(
            adaptation_mask(target_unlabeled["rejected"], rejected_policy).sum()
        )

        for strategy in strategies:
            diagnostics: dict = {}
            if strategy == "none":
                X_train = np.concatenate([s["X"][m] for s, m in sources])
                y_pred = _predict_none(X_train, y_train, X_test, reg)
            elif strategy == "ea":
                y_pred, diagnostics = _predict_ea(
                    sources, target_unlabeled, X_test, y_train_parts, reg, rejected_policy
                )
            else:
                y_pred, diagnostics = _predict_coral(
                    sources, target_unlabeled, X_test, y_train_parts, reg, rejected_policy
                )
            row = {
                "target_subject": f"A{target:02d}",
                "strategy": strategy,
                "rejected_policy": rejected_policy,
                "csp_reg": "None" if reg is None else reg,
                "n_source_subjects": len(sources),
                "n_train_trials": int(len(y_train)),
                "n_adapt_trials_unlabeled": n_adapt,
                "n_test_trials": int(len(y_test)),
                **_metrics(y_test, y_pred),
                **diagnostics,
            }
            rows.append(row)
            print(f"[A{target:02d}] {strategy:5s} acc={row['accuracy']:.4f}")

    summary = _summarize(rows, strategies, rejected_policy, reg)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"rejected-{rejected_policy}_reg-{reg or 'none'}"
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    results_path = output_dir / f"uda_fold_results_{suffix}.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / f"uda_summary_{suffix}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[saved] {results_path}")
    return rows, summary


def _summarize(rows, strategies, rejected_policy, reg) -> dict:
    by = {s: {r["target_subject"]: r["accuracy"] for r in rows if r["strategy"] == s} for s in strategies}
    summary = {
        "protocol": "UDA: source T (labeled), target T (unlabeled), test target E",
        "rejected_policy": rejected_policy,
        "csp_reg": "None" if reg is None else reg,
        "coral_reg": CORAL_REG,
        "n_subjects": len({r["target_subject"] for r in rows}),
        "strategies": {},
        "paired_vs_none_accuracy": {},
    }
    for s in strategies:
        acc = np.array(list(by[s].values()))
        summary["strategies"][s] = {
            "accuracy_mean": float(acc.mean()),
            "accuracy_sd": float(acc.std(ddof=1)),
        }
    if "none" in by:
        for s in strategies:
            if s == "none":
                continue
            diff = np.array([by[s][k] - by["none"][k] for k in by["none"]])
            summary["paired_vs_none_accuracy"][s] = {
                "mean_diff": float(diff.mean()),
                "sd_diff": float(diff.std(ddof=1)),
                "n_better": int((diff > 0).sum()),
                "n_worse": int((diff < 0).sum()),
                "n_equal": int((diff == 0).sum()),
            }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", type=int, default=list(SUBJECTS))
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--label-dir", type=Path, default=LABEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--rejected-policy", choices=["exclude", "include"], default="exclude")
    parser.add_argument("--reg", choices=["none", "oas"], default="none")
    args = parser.parse_args(argv)
    run_uda_loso(
        processed_dir=args.processed_dir,
        label_dir=args.label_dir,
        output_dir=args.output_dir,
        subjects=args.subjects,
        rejected_policy=args.rejected_policy,
        reg=None if args.reg == "none" else "oas",
    )


if __name__ == "__main__":
    main()
