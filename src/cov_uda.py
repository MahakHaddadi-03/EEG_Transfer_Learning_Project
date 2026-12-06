"""Fast covariance-level UDA runner: CSP + LDA with none / EA / CORAL.

Works on precomputed trial covariance matrices, so a full leave-one-subject-out
run (9 subjects BCI IV-2a, or 54 subjects OpenBMI) takes seconds to minutes and
nested Selector experiments become affordable.

Protocol (same for both datasets; decisions D05-D07, D13):
  source subjects : adaptation/training session, labeled (left/right)
  target adapt    : the target's adaptation session WITHOUT labels (all trials)
  target test     : the target's other session; labels only for final scoring
  BCI IV-2a : adapt/train = session T, test = session E
  OpenBMI   : adapt/train = session 1, test = session 2

Label safety is structural: the prediction functions receive no target label
array at all (only target adaptation covariances and target test covariances).

Math (all exact, no approximation of the data-level methods):
  trial covariance      C = X X^T / T
  EA                    C_aligned = W C W^T,  W = R^(-1/2),  R = mean adapt cov
  CSP (binary)          eigh(C0, C0 + C1), keep 4 filters with eigenvalue
                        farthest from 0.5 (same rule as mne.decoding.CSP)
  CSP log-power feature log( w^T C w )

Run from the project root:
    python -m src.cov_uda --dataset bci2a
    python -m src.cov_uda --dataset openbmi
    python -m src.cov_uda --dataset openbmi --phases train   # sensitivity
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy import linalg, stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score

from src import adaptation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ("none", "ea", "coral")  # core three (kept for continuity)
# Full factorial library, fixed BEFORE running it on OpenBMI (decision D15):
#   covariance alignment in {none, EA, RA}  x  feature alignment in {none, mean, CORAL}
COV_ALIGN = ("none", "ea", "ra")
FEAT_ALIGN = ("none", "mean", "coral")
LIBRARY = ("none", "ea", "ra", "mean", "ea+mean", "ra+mean", "coral", "ea+coral", "ra+coral")
N_COMPONENTS = 4
CORAL_REG = 0.1  # fixed in advance, never tuned
RA_SHRINK = 0.01  # fixed; single-trial covariances of band-passed EEG are near singular
EPS = 1e-10


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------
@dataclass
class Source:
    """A labeled source subject."""

    name: str
    cov_adapt: np.ndarray  # (n, C, C) all trials of the adaptation session (unlabeled use)
    cov_train: np.ndarray  # (m, C, C) left/right trials
    y_train: np.ndarray    # (m,) 0 = left, 1 = right
    _cache: dict = field(default_factory=dict, repr=False, compare=False)  # whiteners, class means


@dataclass
class Target:
    """A target subject. Deliberately holds NO label array."""

    name: str
    cov_adapt: np.ndarray  # (n, C, C) unlabeled adaptation trials
    cov_test: np.ndarray   # (k, C, C) test trials (left/right only)


# --------------------------------------------------------------------------
# Covariance helpers
# --------------------------------------------------------------------------
def trial_covariances(X: np.ndarray) -> np.ndarray:
    """(n, C, S) -> (n, C, C) float64, C = X X^T / S (data are band-passed, zero mean)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[0] == 0:
        raise ValueError("X must have shape (n_trials > 0, n_channels, n_samples)")
    return np.matmul(X, X.transpose(0, 2, 1)) / X.shape[2]


def inv_sqrt(cov: np.ndarray) -> np.ndarray:
    return adaptation._symmetric_power(cov, -0.5, EPS)


def ea_whitener(cov_adapt: np.ndarray) -> np.ndarray:
    """W = R^(-1/2) with R = mean of the (unlabeled) adaptation covariances."""
    reference = np.asarray(cov_adapt, dtype=np.float64).mean(axis=0)
    if not np.isfinite(reference).all():
        raise ValueError("reference matrix contains NaN or infinite values")
    return inv_sqrt(reference)


def csp_filters(cov0: np.ndarray, cov1: np.ndarray, n_components: int = N_COMPONENTS) -> np.ndarray:
    """Binary CSP filters (n_components, C); same selection rule as MNE."""
    values, vectors = linalg.eigh(cov0, cov0 + cov1)
    order = np.argsort(np.abs(values - 0.5))[::-1]
    return vectors[:, order].T[:n_components]


def log_power(filters: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """log( w^T C w ) for every filter and trial: (n, n_filters)."""
    wc = np.matmul(filters[None, :, :], covs)  # (n, k, C)
    power = np.einsum("nkc,kc->nk", wc, filters)
    return np.log(power)


def _class_mean(covs: np.ndarray, y: np.ndarray, label: int) -> np.ndarray:
    return covs[y == label].mean(axis=0)


def _check_sources(sources: list[Source]) -> None:
    if not sources:
        raise ValueError("need at least one source subject")
    for s in sources:
        if set(np.unique(s.y_train)) - {0, 1}:
            raise ValueError(f"{s.name}: labels must be 0/1")


# --------------------------------------------------------------------------
# Riemannian (affine-invariant) mean, used by RA
# --------------------------------------------------------------------------
def _sym_apply(matrix: np.ndarray, fn) -> np.ndarray:
    """Apply fn to the eigenvalues of symmetric matrices (works on stacks)."""
    values, vectors = np.linalg.eigh((matrix + np.swapaxes(matrix, -1, -2)) / 2.0)
    return np.matmul(vectors * fn(values)[..., None, :], np.swapaxes(vectors, -1, -2))


def riemann_mean(
    covs: np.ndarray, tol: float = 1e-9, max_iter: int = 100, shrink: float = 0.0
) -> np.ndarray:
    """Affine-invariant (Karcher) mean of SPD matrices by fixed-point iteration.

    shrink: every matrix is first moved toward a scaled identity,
    (1-shrink) C + shrink tr(C)/n I. Needed for real EEG because a single-trial
    covariance can have eigenvalues at rounding level, where log is undefined.
    The same constant is used for every subject (it is not tuned).
    """
    covs = np.asarray(covs, dtype=np.float64)
    if shrink:
        n = covs.shape[-1]
        scale = np.trace(covs, axis1=-2, axis2=-1)[:, None, None] / n
        covs = (1.0 - shrink) * covs + shrink * scale * np.eye(n)
    mean = covs.mean(axis=0)
    for _ in range(max_iter):
        root = _sym_apply(mean, np.sqrt)
        inv_root = _sym_apply(mean, lambda v: 1.0 / np.sqrt(v))
        tangent = _sym_apply(np.matmul(np.matmul(inv_root, covs), inv_root), np.log).mean(axis=0)
        mean = np.matmul(np.matmul(root, _sym_apply(tangent, np.exp)), root)
        if np.linalg.norm(tangent) < tol * max(1.0, np.linalg.norm(mean)):
            break
    return (mean + mean.T) / 2.0


def whitener(cov_adapt: np.ndarray, cov_align: str) -> np.ndarray:
    """Spatial transform W of the covariance-alignment step ('none' -> identity)."""
    n = cov_adapt.shape[-1]
    if cov_align == "none":
        return np.eye(n)
    if cov_align == "ea":
        return ea_whitener(cov_adapt)
    if cov_align == "ra":
        ref = riemann_mean(cov_adapt, shrink=RA_SHRINK)
        if not np.isfinite(ref).all():
            raise ValueError("Riemannian reference contains NaN or infinite values")
        return inv_sqrt(ref)
    raise ValueError(f"unknown covariance alignment: {cov_align}")


def _source_whitener(s: Source, cov_align: str) -> np.ndarray:
    key = ("W", cov_align)
    if key not in s._cache:
        s._cache[key] = whitener(s.cov_adapt, cov_align)
    return s._cache[key]


def _source_class_means(s: Source):
    if "cm" not in s._cache:
        s._cache["cm"] = tuple((s.cov_train[s.y_train == k].sum(axis=0), int((s.y_train == k).sum())) for k in (0, 1))
    return s._cache["cm"]


# --------------------------------------------------------------------------
# Strategies. A strategy = covariance alignment x feature alignment.
# Every step uses only unlabeled target data (cov_adapt) and the source labels.
# --------------------------------------------------------------------------
def _fit_predict(Ftr, ytr, Fte):
    lda = LinearDiscriminantAnalysis().fit(Ftr, ytr)
    return lda.predict(Fte)


def predict_strategy(sources: list[Source], target: Target, cov_align: str, feat_align: str) -> tuple[np.ndarray, dict]:
    if cov_align not in COV_ALIGN or feat_align not in FEAT_ALIGN:
        raise ValueError("unknown alignment")
    _check_sources(sources)
    ws = [_source_whitener(s, cov_align) for s in sources]
    # Aligned pooled class-mean covariances: mean_k = sum_s W_s S_sk W_s^T / n_k
    pooled = []
    for k in (0, 1):
        total, count = 0.0, 0
        for s, w in zip(sources, ws):
            ssum, n = _source_class_means(s)[k]
            total = total + w @ ssum @ w.T
            count += n
        pooled.append(total / count)
    filt = csp_filters(pooled[0], pooled[1])
    w_t = whitener(target.cov_adapt, cov_align)
    diag = {}
    if cov_align != "none":
        diag["target_ref_cond"] = float(np.linalg.cond(np.linalg.inv(w_t) @ np.linalg.inv(w_t).T))
    f_test = log_power(filt @ w_t, target.cov_test)
    train_feats, ys = [], []
    need_adapt = feat_align != "none"
    f_adapt_t = log_power(filt @ w_t, target.cov_adapt) if need_adapt else None
    for s, w in zip(sources, ws):
        f_tr = log_power(filt @ w, s.cov_train)
        if feat_align == "mean":
            f_tr = f_tr - log_power(filt @ w, s.cov_adapt).mean(axis=0)
        elif feat_align == "coral":
            a = adaptation.coral_matrix(log_power(filt @ w, s.cov_adapt), f_adapt_t, reg=CORAL_REG)
            f_tr = f_tr @ a
        train_feats.append(f_tr)
        ys.append(s.y_train)
    if feat_align == "mean":
        f_test = f_test - f_adapt_t.mean(axis=0)
    return _fit_predict(np.concatenate(train_feats), np.concatenate(ys), f_test), diag


def _make(cov_align: str, feat_align: str) -> Callable:
    def predictor(sources, target):
        return predict_strategy(sources, target, cov_align, feat_align)
    return predictor


def predict_none(sources, target):
    return predict_strategy(sources, target, "none", "none")


def predict_ea(sources, target):
    return predict_strategy(sources, target, "ea", "none")


def predict_coral(sources, target):
    return predict_strategy(sources, target, "none", "coral")


def _name(c: str, f: str) -> str:
    return c if f == "none" else (f if c == "none" else f"{c}+{f}")


PREDICTORS: dict[str, Callable] = {_name(c, f): _make(c, f) for c in COV_ALIGN for f in FEAT_ALIGN}
assert set(PREDICTORS) == set(LIBRARY)


def register_strategy(name: str, fn: Callable) -> None:
    """Add a new label-free strategy: fn(sources, target) -> (y_pred, diagnostics)."""
    PREDICTORS[name] = fn


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
def load_bci2a(
    subjects: Iterable[int],
    processed_dir: Path | None = None,
    label_dir: Path | None = None,
    rejected_policy: str = "exclude",
):
    """Return (sources_by_subject, targets_by_subject, y_test_by_subject).

    y_test is returned separately and only used by the scorer.
    """
    from src.csp_lda_baseline import BINARY_CLASSES, LABEL_DIR, PROCESSED_DIR, _load_and_validate, make_trial_mask
    from src.uda_csp_lda import adaptation_mask, load_unlabeled

    processed_dir = Path(processed_dir or PROCESSED_DIR)
    label_dir = Path(label_dir or LABEL_DIR)
    sources, targets, y_tests = {}, {}, {}
    for s in subjects:
        t_stem, e_stem = f"A{s:02d}T", f"A{s:02d}E"
        sess = _load_and_validate(t_stem, processed_dir, label_dir)
        mask = make_trial_mask(sess, rejected_policy=rejected_policy, classes=BINARY_CLASSES)
        covs_all = trial_covariances(sess["X"])
        adapt = covs_all[adaptation_mask(sess["rejected"], rejected_policy)]
        sources[s] = Source(f"A{s:02d}", adapt, covs_all[mask], np.asarray(sess["y"])[mask])
        # Target role: the adaptation session is read WITHOUT labels.
        unl = load_unlabeled(t_stem, processed_dir)
        adapt_t = trial_covariances(unl["X"])[adaptation_mask(unl["rejected"], rejected_policy)]
        test = _load_and_validate(e_stem, processed_dir, label_dir)
        tmask = make_trial_mask(test, rejected_policy=rejected_policy, classes=BINARY_CLASSES)
        targets[s] = Target(f"A{s:02d}", adapt_t, trial_covariances(test["X"])[tmask])
        y_tests[s] = np.asarray(test["y"])[tmask]
    return sources, targets, y_tests


def load_openbmi(
    subjects: Iterable[int],
    processed_dir: Path | None = None,
    phases: str = "both",
    max_abs_uv: float | None = None,
):
    """OpenBMI: session 1 = adapt/train, session 2 = test.

    phases: 'both' (train+test phase, 200 trials), 'train' (100 trials, no
    feedback) or 'test' (100 trials, online feedback). Applied to every set.
    max_abs_uv: optional sensitivity analysis. A trial is dropped (in every set,
    from its own amplitude only, never from labels) when max |x| exceeds this
    fixed threshold. Assumes the stored data are in microvolts (unverified).
    """
    if phases not in {"both", "train", "test"}:
        raise ValueError("phases must be both, train or test")
    processed_dir = Path(processed_dir or PROJECT_ROOT / "data" / "processed" / "openbmi")
    keep_phase = {"both": (0, 1), "train": (0,), "test": (1,)}[phases]

    def read(subject: int, session: int, with_labels: bool):
        path = processed_dir / f"S{subject:02d}_sess{session}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing processed file: {path}")
        keys = ["X", "phase", "rejected"] + (["y"] if with_labels else [])
        with np.load(path) as f:
            d = {k: f[k] for k in keys}
        sel = np.isin(d["phase"], keep_phase) & ~d["rejected"].astype(bool)
        if max_abs_uv is not None:
            peak = np.abs(d["X"]).max(axis=(1, 2))
            if with_labels:  # count each session once
                dropped[0] += int((sel & (peak > max_abs_uv)).sum())
            sel &= peak <= max_abs_uv
        covs = trial_covariances(d["X"][sel])
        y = d["y"][sel] if with_labels else None
        return covs, y

    dropped = [0]
    load_openbmi.last_dropped = dropped
    sources, targets, y_tests = {}, {}, {}
    for s in subjects:
        covs1, y1 = read(s, 1, True)
        sources[s] = Source(f"S{s:02d}", covs1, covs1, y1)
        # Target role: adaptation session read WITHOUT labels.
        covs1_unl, _ = read(s, 1, False)
        covs2, y2 = read(s, 2, True)
        targets[s] = Target(f"S{s:02d}", covs1_unl, covs2)
        y_tests[s] = y2
    return sources, targets, y_tests


# --------------------------------------------------------------------------
# LOSO runner and summary
# --------------------------------------------------------------------------
def _metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def run_loso(sources, targets, y_tests, strategies=STRATEGIES, verbose=True, predictions=None) -> list[dict]:
    subjects = sorted(sources)
    if len(subjects) < 3:
        raise ValueError("need at least three subjects")
    rows = []
    for t in subjects:
        src = [sources[s] for s in subjects if s != t]
        for strategy in strategies:
            y_pred, diag = PREDICTORS[strategy](src, targets[t])
            m = _metrics(y_tests[t], y_pred)
            if predictions is not None:
                predictions[(targets[t].name, strategy)] = (np.asarray(y_tests[t]), np.asarray(y_pred))
            rows.append({
                "target_subject": targets[t].name,
                "strategy": strategy,
                "n_source_subjects": len(src),
                "n_train_trials": int(sum(len(s.y_train) for s in src)),
                "n_adapt_trials_unlabeled": int(len(targets[t].cov_adapt)),
                "n_test_trials": int(len(y_tests[t])),
                "pred_right_fraction": float(np.mean(np.asarray(y_pred) == 1)),
                **m, **diag,
            })
            if verbose:
                print(f"[{targets[t].name}] {strategy:6s} acc={m['accuracy']:.4f} ba={m['balanced_accuracy']:.4f}")
    return rows


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(rows: list[dict], strategies: Iterable[str], metric: str = "balanced_accuracy") -> dict:
    strategies = tuple(strategies)
    subjects = sorted({r["target_subject"] for r in rows})
    table = {s: np.array([next(r[metric] for r in rows if r["strategy"] == s and r["target_subject"] == k)
                          for k in subjects]) for s in strategies}
    out = {
        "metric": metric, "n_subjects": len(subjects), "coral_reg": CORAL_REG,
        "strategies": {s: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))} for s, v in table.items()},
        "best_fixed_strategy": max(strategies, key=lambda s: table[s].mean()),
        "paired_vs_none": {},
    }
    if "none" in table:
        for s in strategies:
            if s == "none":
                continue
            d = table[s] - table["none"]
            entry = {
                "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                "bootstrap95_ci": _bootstrap_ci(d),
                "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum()), "n_equal": int((d == 0).sum()),
            }
            if len(d) >= 6 and np.any(d != 0):
                entry["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue)
                entry["paired_t_p"] = float(stats.ttest_rel(table[s], table["none"]).pvalue)
            out["paired_vs_none"][s] = entry
    stacked = np.vstack([table[s] for s in strategies])
    out["oracle_upper_bound"] = {
        "mean": float(stacked.max(axis=0).mean()),
        "minus_best_fixed": float(stacked.max(axis=0).mean() - table[out["best_fixed_strategy"]].mean()),
        "n_subjects_where_each_strategy_is_best": {
            s: int((stacked.argmax(axis=0) == i).sum()) for i, s in enumerate(strategies)},
        "note": "Per-subject best strategy chosen with test labels: upper bound only, never deployable; "
                "inflated by noise (winner's curse).",
    }
    return out


def save(rows, summary, out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out_dir / f"cov_uda_fold_results_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"cov_uda_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["bci2a", "openbmi"], required=True)
    p.add_argument("--subjects", nargs="+", type=int, default=None)
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--label-dir", type=Path, default=None)
    p.add_argument("--phases", choices=["both", "train", "test"], default="both")
    p.add_argument("--rejected-policy", choices=["exclude", "include"], default="exclude")
    p.add_argument("--strategies", nargs="+", default=list(LIBRARY), choices=sorted(LIBRARY))
    p.add_argument("--save-predictions", action="store_true",
                   help="also save per-trial predictions (needed for the split-half headroom analysis)")
    p.add_argument("--max-abs-uv", type=float, default=None,
                   help="OpenBMI sensitivity: drop trials whose peak |amplitude| exceeds this (assumes microvolts)")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "cov_uda")
    a = p.parse_args(argv)
    if a.dataset == "bci2a":
        subjects = a.subjects or list(range(1, 10))
        data = load_bci2a(subjects, a.processed_dir, a.label_dir, a.rejected_policy)
        tag = f"bci2a_{a.rejected_policy}"
    else:
        subjects = a.subjects or list(range(1, 55))
        data = load_openbmi(subjects, a.processed_dir, a.phases, a.max_abs_uv)
        tag = f"openbmi_{a.phases}" + (f"_maxabs{a.max_abs_uv:g}" if a.max_abs_uv is not None else "")
        if a.max_abs_uv is not None:
            print(f"[amplitude filter] dropped {load_openbmi.last_dropped[0]} trials (max_abs_uv={a.max_abs_uv:g})")
    preds = {} if a.save_predictions else None
    rows = run_loso(*data, strategies=a.strategies, predictions=preds)
    if preds is not None:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for (subj, strat), (yt, yp) in preds.items():
            arrays[f"{subj}|true"] = yt
            arrays[f"{subj}|{strat}"] = yp
        np.savez_compressed(a.out_dir / f"cov_uda_predictions_{tag}.npz", **arrays)
    summary = summarize(rows, a.strategies)
    summary["dataset"], summary["tag"] = a.dataset, tag
    summary["accuracy_summary"] = summarize(rows, a.strategies, "accuracy")["strategies"]
    save(rows, summary, a.out_dir, tag)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
