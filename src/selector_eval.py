"""Strategy Selector experiment (nested, subject-wise, label-free at the target).

Question: using ONLY the unlabeled adaptation data of a new subject, can a
selector pick among the strategy FAMILIES none / ea / ra better than always
using one fixed strategy?

Leakage control (nested leave-one-subject-out):
  for every held-out subject h
    * the selector is trained on the OTHER subjects j != h;
    * the outcome of strategy s on training subject j is computed with source
      subjects excluding BOTH j and h, so h's labeled data never touches the
      selector's training data;
    * h's own outcome (the thing we finally score) uses all subjects except h.
  Selector inputs are covariance statistics of the unlabeled adaptation session
  (plus a distance to the source subjects). No test-session information, no
  labels of the held-out subject.

Selectors (fixed in advance, nothing tuned on the held-out subject):
  fixed_none / fixed_ea / fixed_ra, fixed_best_train (best mean on training
  subjects), ridge (alpha=10), boosting (shallow GradientBoostingRegressor),
  random (mean of the families), oracle (upper bound, uses test labels).

Run from the project root:
    python -m src.selector_eval prepare  --dataset openbmi      # heavy, resumable
    python -m src.selector_eval evaluate --tag openbmi_both
    python -m src.selector_eval headroom --predictions outputs/cov_uda/cov_uda_predictions_openbmi_both.npz
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score

from src import cov_uda as cu

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("none", "ea", "ra")
FEATURES = ("log_trace", "log_cond", "spec_entropy", "dispersion", "dist_to_sources")
RIDGE_ALPHA = 10.0
OUT_DIR = PROJECT_ROOT / "outputs" / "cov_uda"


# --------------------------------------------------------------------------
# Unlabeled subject features
# --------------------------------------------------------------------------
def _log_spd(m: np.ndarray) -> np.ndarray:
    return cu._sym_apply(m, lambda v: np.log(np.maximum(v, 1e-12 * v.max())))


def subject_descriptor(cov_adapt: np.ndarray) -> tuple[dict, np.ndarray]:
    """Features that depend on one subject's unlabeled adaptation covariances only.

    Returns (features without dist_to_sources, log of the mean covariance).
    """
    cov_adapt = np.asarray(cov_adapt, dtype=np.float64)
    ref = cov_adapt.mean(axis=0)
    n = ref.shape[0]
    eig = np.linalg.eigvalsh((ref + ref.T) / 2.0)
    eig = np.maximum(eig, 1e-12 * eig.max())
    p = eig / eig.sum()
    inv_root = cu.inv_sqrt(ref)
    whitened = np.matmul(np.matmul(inv_root, cov_adapt), inv_root)
    logs = cu._sym_apply(whitened, lambda v: np.log(np.maximum(v, 1e-12)))
    feats = {
        "log_trace": float(np.log(eig.sum() / n)),
        "log_cond": float(np.log(eig.max() / eig.min())),
        "spec_entropy": float(-(p * np.log(p)).sum()),
        "dispersion": float(np.linalg.norm(logs, axis=(1, 2)).mean()),
    }
    return feats, _log_spd(ref)


def feature_vector(feats: dict, log_ref: np.ndarray, source_log_refs: list[np.ndarray]) -> np.ndarray:
    dist = float(np.linalg.norm(log_ref - np.mean(source_log_refs, axis=0)))
    full = {**feats, "dist_to_sources": dist}
    return np.array([full[k] for k in FEATURES])


# --------------------------------------------------------------------------
# Nested outcomes (heavy part)
# --------------------------------------------------------------------------
def nested_outcomes(sources, targets, y_tests, families=FAMILIES, out_csv: Path | None = None, verbose=True):
    """Rows: held_out, subject, strategy, ba.  subject == held_out is the final test outcome."""
    subjects = sorted(sources)
    done: set[int] = set()
    rows: list[dict] = []
    if out_csv is not None and Path(out_csv).is_file():
        with open(out_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["held_out"], r["subject"], r["ba"] = int(r["held_out"]), int(r["subject"]), float(r["ba"])
                rows.append(r)
        done = {r["held_out"] for r in rows}
    for h in subjects:
        if h in done:
            continue
        new = []
        for j in subjects:
            src = [sources[s] for s in subjects if s not in (h, j)]
            for strat in families:
                y_pred, _ = cu.PREDICTORS[strat](src, targets[j])
                ba = float(balanced_accuracy_score(y_tests[j], y_pred))
                new.append({"held_out": h, "subject": j, "strategy": strat, "ba": ba})
        rows.extend(new)
        if out_csv is not None:
            _append_rows(out_csv, new)
        if verbose:
            print(f"[nested] held-out {h} done ({len(done) + 1}/{len(subjects)})", flush=True)
        done.add(h)
    return rows


def _append_rows(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["held_out", "subject", "strategy", "ba"])
        if new_file:
            w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# Selector evaluation (fast, from tables)
# --------------------------------------------------------------------------
def _table(rows, families):
    """held_out -> subject -> np.array of BA per family."""
    out: dict = {}
    for r in rows:
        out.setdefault(int(r["held_out"]), {}).setdefault(int(r["subject"]), {})[r["strategy"]] = float(r["ba"])
    return {h: {j: np.array([v[f] for f in families]) for j, v in d.items()} for h, d in out.items()}


def _regressors(kind: str):
    if kind == "ridge":
        return lambda: Ridge(alpha=RIDGE_ALPHA)
    return lambda: GradientBoostingRegressor(
        n_estimators=50, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)


def evaluate(rows, descriptors: dict, families=FAMILIES) -> dict:
    """descriptors: subject -> (feature dict, log_ref)."""
    table = _table(rows, families)
    subjects = sorted(table)
    chosen: dict[str, list] = {}
    scores: dict[str, list] = {}

    def record(name, h, pick_idx, truth):
        chosen.setdefault(name, []).append(int(pick_idx))
        scores.setdefault(name, []).append(float(truth[pick_idx]))

    for h in subjects:
        truth = table[h][h]
        train = [j for j in subjects if j != h]
        # training outcomes use sources excluding h and j (nested)
        Y = np.array([table[h][j] for j in train])            # (n_train, n_families)
        src_logs = lambda excl: [descriptors[s][1] for s in subjects if s not in excl]
        X = np.array([feature_vector(*descriptors[j], src_logs({h, j})) for j in train])
        x_h = feature_vector(*descriptors[h], src_logs({h})).reshape(1, -1)
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
        Xz, xz = (X - mu) / sd, (x_h - mu) / sd
        for i, f in enumerate(families):
            record(f"fixed_{f}", h, i, truth)
        record("fixed_best_train", h, int(np.argmax(Y.mean(axis=0))), truth)
        for kind in ("ridge", "boosting"):
            pred = [_regressors(kind)().fit(Xz, Y[:, i]).predict(xz)[0] for i in range(len(families))]
            record(kind, h, int(np.argmax(pred)), truth)
        chosen.setdefault("oracle", []).append(int(np.argmax(truth)))
        scores.setdefault("oracle", []).append(float(truth.max()))
        scores.setdefault("random_expected", []).append(float(truth.mean()))
    baseline = np.array(scores["fixed_ea"]) if "fixed_ea" in scores else None
    out = {"n_subjects": len(subjects), "families": list(families), "features": list(FEATURES), "selectors": {}}
    for name, v in scores.items():
        v = np.array(v)
        entry = {"mean_ba": float(v.mean()), "sd": float(v.std(ddof=1))}
        if name in chosen and not name.startswith("fixed_") and name != "oracle":
            counts = np.bincount(chosen[name], minlength=len(families))
            entry["selection_counts"] = {f: int(c) for f, c in zip(families, counts)}
        if baseline is not None and name != "fixed_ea":
            d = v - baseline
            entry["diff_vs_fixed_ea"] = float(d.mean())
            entry["bootstrap95_ci_vs_fixed_ea"] = cu._bootstrap_ci(d)
            if np.any(d != 0) and len(d) >= 6:
                entry["wilcoxon_p_vs_fixed_ea"] = float(stats.wilcoxon(d).pvalue)
        out["selectors"][name] = entry
    out["note"] = ("oracle uses test labels (upper bound, never deployable). A selector only helps if its "
                   "diff_vs_fixed_ea is positive with a confidence interval excluding 0.")
    return out


# --------------------------------------------------------------------------
# Split-half headroom: how much of the oracle gain survives label noise?
# --------------------------------------------------------------------------
def split_half_headroom(preds: dict[str, np.ndarray], families=FAMILIES, n_rep: int = 200, seed: int = 0) -> dict:
    """preds: '<subject>|true' and '<subject>|<strategy>' arrays of per-trial values.

    For each subject, trials are split in two random halves; the strategy is
    chosen by balanced accuracy on half A and scored on half B (and vice versa).
    This estimates the oracle gain that is real, not selection on noise.
    """
    rng = np.random.default_rng(seed)
    subjects = sorted({k.split("|")[0] for k in preds})
    chosen_scores, fixed_scores = [], {f: [] for f in families}
    for subj in subjects:
        y = preds[f"{subj}|true"]
        P = {f: preds[f"{subj}|{f}"] for f in families}
        cs, fs = [], {f: [] for f in families}
        for _ in range(n_rep):
            perm = rng.permutation(len(y))
            for a, b in ((perm[: len(y) // 2], perm[len(y) // 2:]), (perm[len(y) // 2:], perm[: len(y) // 2])):
                ba_a = [balanced_accuracy_score(y[a], P[f][a]) for f in families]
                ba_b = [balanced_accuracy_score(y[b], P[f][b]) for f in families]
                cs.append(ba_b[int(np.argmax(ba_a))])
                for f, v in zip(families, ba_b):
                    fs[f].append(v)
        chosen_scores.append(np.mean(cs))
        for f in families:
            fixed_scores[f].append(np.mean(fs[f]))
    fixed_means = {f: float(np.mean(v)) for f, v in fixed_scores.items()}
    best_fixed = max(fixed_means, key=fixed_means.get)
    diff = np.array(chosen_scores) - np.array(fixed_scores[best_fixed])
    return {
        "n_subjects": len(subjects), "n_repeats": n_rep,
        "fixed_mean_ba_on_held_half": fixed_means, "best_fixed": best_fixed,
        "split_half_oracle_mean_ba": float(np.mean(chosen_scores)),
        "split_half_oracle_minus_best_fixed": float(diff.mean()),
        "bootstrap95_ci": cu._bootstrap_ci(diff),
        "note": "Choose on one half of the trials, score on the other half. Positive and CI above 0 "
                "means a real, label-noise-robust headroom for per-subject selection.",
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _load(a):
    if a.dataset == "bci2a":
        subjects = a.subjects or list(range(1, 10))
        return cu.load_bci2a(subjects, a.processed_dir, a.label_dir), f"bci2a_exclude"
    subjects = a.subjects or list(range(1, 55))
    tag = f"openbmi_{a.phases}" + (f"_maxabs{a.max_abs_uv:g}" if a.max_abs_uv is not None else "")
    return cu.load_openbmi(subjects, a.processed_dir, a.phases, a.max_abs_uv), tag


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--dataset", choices=["bci2a", "openbmi"], required=True)
    pr.add_argument("--subjects", nargs="+", type=int, default=None)
    pr.add_argument("--processed-dir", type=Path, default=None)
    pr.add_argument("--label-dir", type=Path, default=None)
    pr.add_argument("--phases", choices=["both", "train", "test"], default="both")
    pr.add_argument("--max-abs-uv", type=float, default=None)
    pr.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--tag", required=True)
    ev.add_argument("--out-dir", type=Path, default=OUT_DIR)
    hd = sub.add_parser("headroom")
    hd.add_argument("--predictions", type=Path, required=True)
    hd.add_argument("--families", nargs="+", default=list(FAMILIES))
    a = p.parse_args(argv)

    if a.cmd == "prepare":
        (sources, targets, y_tests), tag = _load(a)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        desc = {j: subject_descriptor(targets[j].cov_adapt) for j in sources}
        np.savez(a.out_dir / f"selector_descriptors_{tag}.npz",
                 subjects=np.array(sorted(desc)),
                 feats=np.array([[desc[j][0][k] for k in FEATURES[:4]] for j in sorted(desc)]),
                 log_ref=np.array([desc[j][1] for j in sorted(desc)]))
        nested_outcomes(sources, targets, y_tests, out_csv=a.out_dir / f"selector_outcomes_{tag}.csv")
        print(f"[done] now run: python -m src.selector_eval evaluate --tag {tag}")
    elif a.cmd == "evaluate":
        with np.load(a.out_dir / f"selector_descriptors_{a.tag}.npz") as f:
            subjects = f["subjects"].tolist()
            desc = {int(j): (dict(zip(FEATURES[:4], f["feats"][i].tolist())), f["log_ref"][i])
                    for i, j in enumerate(subjects)}
        with open(a.out_dir / f"selector_outcomes_{a.tag}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        # the subject numbering of the descriptors must match the outcome table
        out = evaluate(rows, desc)
        (a.out_dir / f"selector_summary_{a.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    else:
        with np.load(a.predictions) as f:
            preds = {k: f[k] for k in f.files}
        out = split_half_headroom(preds, tuple(a.families))
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
