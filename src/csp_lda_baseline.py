"""Stage 4: zero-shot cross-subject (cross-session) CSP + LDA baseline.

Each LOSO fold trains on Session T of eight source subjects and evaluates on
Session E of the held-out subject. The held-out subject's Session T is never
loaded. Target labels are used only when computing final test metrics.

Run from the project root:
    python -m src.csp_lda_baseline
    python -m src.csp_lda_baseline --subjects 1 2
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import mne
import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from sklearn.pipeline import Pipeline

from src.labels import load_session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "bci2a"
LABEL_DIR = PROJECT_ROOT / "data" / "raw" / "BCI_IV_2a_labels"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage4_csp_lda"
SUBJECTS = tuple(range(1, 10))
BINARY_CLASSES = (0, 1)

MAIN_CONFIG = {
    "n_components": 4,
    "reg": None,
    "log": True,
    "lda": "default",
    "rejected_policy": "exclude",
}


def make_trial_mask(
    session: dict,
    *,
    rejected_policy: str = "exclude",
    classes: Iterable[int] = BINARY_CLASSES,
) -> np.ndarray:
    """Select binary-class trials, optionally excluding rejected trials."""
    if rejected_policy not in {"exclude", "include"}:
        raise ValueError("rejected_policy must be 'exclude' or 'include'")
    y = np.asarray(session["y"])
    rejected = np.asarray(session["rejected"], dtype=bool)
    if y.ndim != 1 or rejected.shape != y.shape:
        raise ValueError("y and rejected must be 1-D arrays with identical shape")
    mask = np.isin(y, tuple(classes))
    if rejected_policy == "exclude":
        mask &= ~rejected
    return mask


def make_pipeline(*, n_components: int = 4, reg: str | None = None) -> Pipeline:
    """Create the fixed CSP -> default LDA pipeline."""
    if reg not in (None, "oas"):
        raise ValueError("reg must be None or 'oas'")
    return Pipeline(
        steps=[
            (
                "csp",
                CSP(
                    n_components=n_components,
                    reg=reg,
                    log=True,
                    cov_est="concat",
                    transform_into="average_power",
                ),
            ),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )


def _validate_session(session: dict, stem: str) -> None:
    X = np.asarray(session["X"])
    y = np.asarray(session["y"])
    rejected = np.asarray(session["rejected"])
    ch_names = [str(c) for c in np.asarray(session["ch_names"]).tolist()]
    if X.ndim != 3 or X.shape[0] != y.size or X.shape[0] != rejected.size:
        raise ValueError(f"{stem}: inconsistent X/y/rejected dimensions")
    if X.shape[1:] != (22, 500):
        raise ValueError(f"{stem}: expected X shape (trials, 22, 500), got {X.shape}")
    if X.shape[1] != len(ch_names):
        raise ValueError(f"{stem}: channel count does not match ch_names")
    if float(session["sfreq"]) != 250.0:
        raise ValueError(f"{stem}: expected sfreq=250 Hz, got {session['sfreq']}")
    if not np.isfinite(X).all():
        raise ValueError(f"{stem}: X contains NaN or infinite values")
    if not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError(f"{stem}: unexpected class labels")
    if len(set(ch_names)) != len(ch_names):
        raise ValueError(f"{stem}: duplicate channel names")


def _load_and_validate(stem: str, processed_dir: Path, label_dir: Path) -> dict:
    session = load_session(stem, processed_dir=processed_dir, label_dir=label_dir)
    _validate_session(session, stem)
    return session


def _class_counts(y: np.ndarray) -> tuple[int, int]:
    return int(np.sum(y == 0)), int(np.sum(y == 1))


def run_loso(
    *,
    processed_dir: str | Path = PROCESSED_DIR,
    label_dir: str | Path = LABEL_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    subjects: Iterable[int] = SUBJECTS,
    rejected_policy: str = "exclude",
    reg: str | None = None,
) -> tuple[list[dict], dict]:
    """Run one fixed configuration over the requested LOSO folds."""
    if rejected_policy not in {"exclude", "include"}:
        raise ValueError("rejected_policy must be 'exclude' or 'include'")
    subjects = tuple(int(s) for s in subjects)
    if len(subjects) < 2 or len(set(subjects)) != len(subjects):
        raise ValueError("Provide at least two unique subjects")
    if any(s not in SUBJECTS for s in subjects):
        raise ValueError("Subject IDs must be in 1..9")

    processed_dir, label_dir = Path(processed_dir), Path(label_dir)
    output_dir = Path(output_dir)
    rows: list[dict] = []

    for target in subjects:
        # Only source T sessions and target E are loaded. Target T is not used.
        source_sessions = []
        for source in subjects:
            if source == target:
                continue
            stem = f"A{source:02d}T"
            source_sessions.append((stem, _load_and_validate(stem, processed_dir, label_dir)))

        target_stem = f"A{target:02d}E"
        target_session = _load_and_validate(target_stem, processed_dir, label_dir)

        reference_channels = [str(c) for c in source_sessions[0][1]["ch_names"].tolist()]
        for stem, session in source_sessions[1:]:
            names = [str(c) for c in session["ch_names"].tolist()]
            if names != reference_channels:
                raise ValueError(
                    f"Channel names/order mismatch: {stem} differs from "
                    f"{source_sessions[0][0]}"
                )
        target_channels = [str(c) for c in target_session["ch_names"].tolist()]
        if target_channels != reference_channels:
            raise ValueError(
                f"Channel names/order mismatch: {target_stem} differs from source"
            )

        X_parts, y_parts = [], []
        source_rejected_binary = 0
        source_subject_counts = {}
        for stem, session in source_sessions:
            y_all = np.asarray(session["y"])
            rejected = np.asarray(session["rejected"], dtype=bool)
            source_rejected_binary += int(np.sum(np.isin(y_all, BINARY_CLASSES) & rejected))
            mask = make_trial_mask(session, rejected_policy=rejected_policy)
            source_subject_counts[stem[:3]] = {
                "n_train": int(mask.sum()),
                "n_left": int(np.sum(y_all[mask] == 0)),
                "n_right": int(np.sum(y_all[mask] == 1)),
                "n_rejected_binary": int(np.sum(np.isin(y_all, BINARY_CLASSES) & rejected)),
            }
            X_parts.append(np.asarray(session["X"])[mask])
            y_parts.append(y_all[mask])

        X_train = np.concatenate(X_parts, axis=0)
        y_train = np.concatenate(y_parts, axis=0)
        if set(np.unique(y_train)) != {0, 1}:
            raise ValueError(f"Fold A{target:02d}: source training data must contain both classes")

        y_target_all = np.asarray(target_session["y"])
        target_rejected_binary = int(
            np.sum(np.isin(y_target_all, BINARY_CLASSES) & np.asarray(target_session["rejected"], dtype=bool))
        )
        test_mask = make_trial_mask(target_session, rejected_policy=rejected_policy)
        X_test = np.asarray(target_session["X"])[test_mask]
        y_test = y_target_all[test_mask]
        if set(np.unique(y_test)) != {0, 1}:
            raise ValueError(f"Fold A{target:02d}: target test data must contain both classes")

        model = make_pipeline(n_components=4, reg=reg)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        train_left, train_right = _class_counts(y_train)
        test_left, test_right = _class_counts(y_test)
        rows.append(
            {
                "target_subject": f"A{target:02d}",
                "method": "zero_shot_cross_subject_cross_session_CSP_LDA",
                "rejected_policy": rejected_policy,
                "csp_n_components": 4,
                "csp_reg": "None" if reg is None else reg,
                "csp_log": True,
                "n_source_subjects": len(source_sessions),
                "n_train_trials": int(len(y_train)),
                "n_train_left": train_left,
                "n_train_right": train_right,
                "n_train_rejected_binary": source_rejected_binary,
                "n_train_rejected_excluded": source_rejected_binary if rejected_policy == "exclude" else 0,
                "source_subject_counts": json.dumps(source_subject_counts, sort_keys=True),
                "n_test_trials": int(len(y_test)),
                "n_test_left": test_left,
                "n_test_right": test_right,
                "n_test_rejected_binary": target_rejected_binary,
                "n_test_rejected_excluded": target_rejected_binary if rejected_policy == "exclude" else 0,
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "cohen_kappa": float(cohen_kappa_score(y_test, y_pred)),
            }
        )
        print(
            f"[A{target:02d}] train={len(y_train)} test={len(y_test)} "
            f"acc={rows[-1]['accuracy']:.4f} "
            f"bacc={rows[-1]['balanced_accuracy']:.4f} "
            f"kappa={rows[-1]['cohen_kappa']:.4f}"
        )

    metric_names = ("accuracy", "balanced_accuracy", "cohen_kappa")
    summary = {
        "method": "zero_shot_cross_subject_cross_session_CSP_LDA",
        "rejected_policy": rejected_policy,
        "csp_n_components": 4,
        "csp_reg": "None" if reg is None else reg,
        "csp_log": True,
        "source_pooling": "concatenate_all_source_trials; trial-count weighted",
        "n_subjects": len(rows),
        "metrics": {
            metric: {
                "mean": float(np.mean([row[metric] for row in rows])),
                "sd": float(np.std([row[metric] for row in rows], ddof=1)),
            }
            for metric in metric_names
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"rejected-{rejected_policy}_reg-{reg or 'none'}"
    results_path = output_dir / f"fold_results_{suffix}.csv"
    summary_path = output_dir / f"summary_{suffix}.json"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary["results_file"] = results_path.name
    summary["mne_version"] = mne.__version__
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {results_path}")
    print(f"[saved] {summary_path}")
    return rows, summary


def run_suite(
    *,
    processed_dir: str | Path = PROCESSED_DIR,
    label_dir: str | Path = LABEL_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    subjects: Iterable[int] = SUBJECTS,
) -> list[dict]:
    """Run main analysis and prespecified sensitivity configurations."""
    configurations = [
        ("exclude", None),       # primary analysis
        ("exclude", "oas"),      # covariance-regularization sensitivity
        ("include", None),       # rejected-trial policy sensitivity
        ("include", "oas"),      # combined sensitivity
    ]
    summaries = []
    for rejected_policy, reg in configurations:
        _, summary = run_loso(
            processed_dir=processed_dir,
            label_dir=label_dir,
            output_dir=output_dir,
            subjects=subjects,
            rejected_policy=rejected_policy,
            reg=reg,
        )
        summaries.append(summary)
    return summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", type=int, default=list(SUBJECTS))
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--label-dir", type=Path, default=LABEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--single",
        action="store_true",
        help="run only the primary configuration (exclude rejected, reg=None)",
    )
    args = parser.parse_args(argv)
    if args.single:
        run_loso(
            processed_dir=args.processed_dir,
            label_dir=args.label_dir,
            output_dir=args.output_dir,
            subjects=args.subjects,
            rejected_policy="exclude",
            reg=None,
        )
    else:
        run_suite(
            processed_dir=args.processed_dir,
            label_dir=args.label_dir,
            output_dir=args.output_dir,
            subjects=args.subjects,
        )


if __name__ == "__main__":
    main()
