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

Behavior features (optional, --behavior): label-free statistics of how each strategy
behaves on the target's UNLABELED adaptation trials (class imbalance of its predictions,
agreement with the other strategies). They come from the same fit that produces the test
predictions, so they cost no extra training. Conservative selector: default to EA and
switch only if the predicted gain exceeds a margin chosen by inner leave-one-out on the
training subjects (margin = infinity, i.e. always EA, is one of the options).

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
# Behavior features (label-free, from predictions on the unlabeled adaptation trials)
# --------------------------------------------------------------------------
def behavior_feature_names(families) -> list[str]:
    return [f"imb_{f}" for f in families] + [f"agr_{f}" for f in families]


def behavior_features(adapt_preds: dict) -> dict:
    """adapt_preds: family -> 0/1 predictions on the unlabeled adaptation trials.

    imb_f : |fraction predicted 'right' - 0.5|  (0 = balanced, 0.5 = constant output)
    agr_f : mean agreement of family f with every other family (1 = identical decisions)
    """
    fams = list(adapt_preds)
    out = {}
    for f in fams:
        out[f"imb_{f}"] = float(abs(np.mean(np.asarray(adapt_preds[f]) == 1) - 0.5))
        others = [g for g in fams if g != f]
        out[f"agr_{f}"] = (float(np.mean([np.mean(np.asarray(adapt_preds[f]) == np.asarray(adapt_preds[g]))
                                          for g in others])) if others else 1.0)
    return out


MARGINS = (0.0, 0.01, 0.02, 0.03, 0.05, float("inf"))


def _ridge_gain_predict(Xz, G, xz, alpha=RIDGE_ALPHA):
    """Ridge prediction of the gain of every family (columns of G) at xz."""
    return np.array([Ridge(alpha=alpha).fit(Xz, G[:, i]).predict(xz)[0] for i in range(G.shape[1])])


def conservative_pick(Xz, Y, xz, ref: int, margins=MARGINS) -> tuple[int, float]:
    """Default to family `ref`; switch to the alternative with the highest predicted gain
    only if that gain exceeds a margin. The margin is chosen by leave-one-out on the
    TRAINING subjects only (ties -> larger margin = more conservative)."""
    G = Y - Y[:, [ref]]
    n, nf = Y.shape
    alts = [i for i in range(nf) if i != ref]
    loo = np.zeros((n, nf))
    for i in range(n):
        keep = np.arange(n) != i
        loo[i] = _ridge_gain_predict(Xz[keep], G[keep], Xz[[i]])

    def pick(pred, m):
        best = max(alts, key=lambda a: pred[a])
        return best if pred[best] > m else ref

    scores = {}
    for m in margins:
        scores[m] = float(np.mean([Y[i, pick(loo[i], m)] for i in range(n)]))
    best_m = max(margins, key=lambda m: (round(scores[m], 12), m))
    return pick(_ridge_gain_predict(Xz, G, xz), best_m), float(best_m)


def confirm_split(subjects, n_confirm: int = 14, seed: int = 20261207):
    """Deterministic development / confirmation split of held-out subjects (by seed only)."""
    subjects = sorted(subjects)
    conf = sorted(int(x) for x in np.random.default_rng(seed).choice(subjects, size=n_confirm, replace=False))
    dev = [s for s in subjects if s not in conf]
    return dev, conf


# --------------------------------------------------------------------------
# Nested outcomes (heavy part)
# --------------------------------------------------------------------------
def nested_outcomes(sources, targets, y_tests, families=FAMILIES, out_csv: Path | None = None, verbose=True,
                    max_train: int | None = None, seed: int = 0, behavior_csv: Path | None = None):
    """Rows: held_out, subject, strategy, ba.  subject == held_out is the final test outcome.

    max_train: compute-budget option. For each held-out subject only a fixed random
    subset of at most `max_train` OTHER subjects gets training outcomes (the subset is
    chosen by seed and held-out id only, never by data). None = all other subjects.
    """
    subjects = sorted(sources)
    done: set[int] = set()
    rows: list[dict] = []
    behavior_rows = _load_behavior(behavior_csv)
    if out_csv is not None and Path(out_csv).is_file():
        with open(out_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["held_out"], r["subject"], r["ba"] = int(r["held_out"]), int(r["subject"]), float(r["ba"])
                rows.append(r)
        done = {r["held_out"] for r in rows}
        _check_resume_compatible(rows, tuple(families), len(subjects), max_train)
        if behavior_csv is not None:
            have = {r["held_out"] for r in behavior_rows}
            if not done <= have:
                raise RuntimeError("behavior file lacks held-out subjects present in the outcome file; "
                                   "use matching files or delete both to restart")
    for h in subjects:
        if h in done:
            continue
        new = []
        new_beh = []
        others = [j for j in subjects if j != h]
        if max_train is not None and max_train < len(others):
            picked = np.random.default_rng(seed * 1000 + h).choice(others, size=max_train, replace=False)
            others = sorted(int(j) for j in picked)
        for j in [h] + others:
            src = [sources[s] for s in subjects if s not in (h, j)]
            tgt = targets[j]
            n_test = len(tgt.cov_test)
            if behavior_csv is not None:
                # one fit gives predictions for the test trials AND the unlabeled adaptation trials
                tgt = cu.Target(tgt.name, tgt.cov_adapt, np.concatenate([tgt.cov_test, tgt.cov_adapt]))
            adapt_preds = {}
            for strat in families:
                y_pred, _ = cu.PREDICTORS[strat](src, tgt)
                ba = float(balanced_accuracy_score(y_tests[j], y_pred[:n_test]))
                new.append({"held_out": h, "subject": j, "strategy": strat, "ba": ba})
                adapt_preds[strat] = np.asarray(y_pred[n_test:])
            if behavior_csv is not None:
                new_beh.append({"held_out": h, "subject": j, **behavior_features(adapt_preds)})
        rows.extend(new)
        behavior_rows.extend(new_beh)
        if out_csv is not None:
            _append_rows(out_csv, new)
        if behavior_csv is not None:
            _append_behavior(behavior_csv, new_beh, behavior_feature_names(families))
        if verbose:
            print(f"[nested] held-out {h} done ({len(done) + 1}/{len(subjects)})", flush=True)
        done.add(h)
    return rows


def _check_resume_compatible(rows: list[dict], families, n_subjects: int, max_train) -> None:
    """Refuse to resume from an outcome file made with a different setup.

    Every held-out fold must contain exactly the requested strategies and the
    expected number of subjects (held-out + training subjects). Otherwise old
    numbers would silently be mixed with the new setup.
    """
    expected_subjects = n_subjects if max_train is None else 1 + min(max_train, n_subjects - 1)
    by_fold: dict[int, dict[int, set]] = {}
    for r in rows:
        by_fold.setdefault(r["held_out"], {}).setdefault(r["subject"], set()).add(r["strategy"])
    for h, subj in by_fold.items():
        if any(strats != set(families) for strats in subj.values()):
            raise RuntimeError(f"existing outcome file has different strategies in fold {h}; "
                               "delete it (or use a new --out-dir) to restart")
        if len(subj) != expected_subjects:
            raise RuntimeError(f"existing outcome file has {len(subj)} subjects in fold {h}, expected "
                               f"{expected_subjects} (different --max-train or subject list); "
                               "delete it (or use a new --out-dir) to restart")


def _append_rows(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["held_out", "subject", "strategy", "ba"])
        if new_file:
            w.writeheader()
        w.writerows(rows)


def _load_behavior(path) -> list[dict]:
    if path is None or not Path(path).is_file():
        return []
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append({k: (int(v) if k in ("held_out", "subject") else float(v)) for k, v in r.items()})
    return out


def _append_behavior(path: Path, rows: list[dict], names: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["held_out", "subject", *names])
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


def evaluate(rows, descriptors: dict, families=FAMILIES, behavior_rows=None, report=None) -> dict:
    """descriptors: subject -> (feature dict, log_ref).

    behavior_rows: optional label-free behavior features per (held_out, subject) pair; adds the
    selectors ridge_beh, boosting_beh, conservative, conservative_beh.
    report: optional list of held-out subjects to score (e.g. the development or the
    confirmation split); training always uses all other subjects' outcomes.
    """
    table = _table(rows, families)
    subjects = sorted(table)
    beh_names = behavior_feature_names(families)
    beh = {}
    for r in behavior_rows or []:
        beh[(r["held_out"], r["subject"])] = np.array([r[k] for k in beh_names])
    ref = list(families).index("ea") if "ea" in families else 0
    report_set = set(subjects if report is None else report)
    chosen: dict[str, list] = {}
    scores: dict[str, list] = {}
    margins_used: dict[str, list] = {}

    def record(name, h, pick_idx, truth):
        chosen.setdefault(name, []).append(int(pick_idx))
        scores.setdefault(name, []).append(float(truth[pick_idx]))

    for h in subjects:
        if h not in report_set:
            continue
        truth = table[h][h]
        train = sorted(j for j in table[h] if j != h)  # subjects that have nested training outcomes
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
        if len(families) > 1:
            pick, margin = conservative_pick(Xz, Y, xz, ref)
            record("conservative", h, pick, truth)
            margins_used.setdefault("conservative", []).append(margin)
        if behavior_rows:
            B = np.array([beh[(h, j)] for j in train])
            b_h = beh[(h, h)].reshape(1, -1)
            Xb = np.hstack([X, B])
            xb = np.hstack([x_h, b_h])
            mub, sdb = Xb.mean(axis=0), Xb.std(axis=0) + 1e-12
            Xbz, xbz = (Xb - mub) / sdb, (xb - mub) / sdb
            for kind in ("ridge", "boosting"):
                pred = [_regressors(kind)().fit(Xbz, Y[:, i]).predict(xbz)[0] for i in range(len(families))]
                record(f"{kind}_beh", h, int(np.argmax(pred)), truth)
            pick, margin = conservative_pick(Xbz, Y, xbz, ref)
            record("conservative_beh", h, pick, truth)
            margins_used.setdefault("conservative_beh", []).append(margin)
        chosen.setdefault("oracle", []).append(int(np.argmax(truth)))
        scores.setdefault("oracle", []).append(float(truth.max()))
        scores.setdefault("random_expected", []).append(float(truth.mean()))
    baseline = np.array(scores["fixed_ea"]) if "fixed_ea" in scores else None
    out = {"n_subjects": len(report_set), "families": list(families), "features": list(FEATURES),
           "behavior_features": beh_names if behavior_rows else [], "selectors": {}}
    for name, v in scores.items():
        v = np.array(v)
        entry = {"mean_ba": float(v.mean()), "sd": float(v.std(ddof=1))}
        if name in chosen and not name.startswith("fixed_") and name != "oracle":
            counts = np.bincount(chosen[name], minlength=len(families))
            entry["selection_counts"] = {f: int(c) for f, c in zip(families, counts)}
            if name in margins_used:
                entry["margin_median"] = float(np.median(margins_used[name]))
                entry["share_switched_from_ea"] = float(np.mean(np.array(chosen[name]) != ref))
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
    pr.add_argument("--max-train", type=int, default=None,
                    help="compute budget: training outcomes for at most this many other subjects per held-out subject")
    pr.add_argument("--families", nargs="+", default=list(FAMILIES), choices=sorted(cu.PREDICTORS))
    pr.add_argument("--behavior", action="store_true",
                    help="also store label-free behavior features (writes *_beh files; full recompute)")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--tag", required=True)
    ev.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ev.add_argument("--families", nargs="+", default=list(FAMILIES), choices=sorted(cu.PREDICTORS))
    ev.add_argument("--behavior", action="store_true", help="use the *_beh files and add behavior-feature selectors")
    ev.add_argument("--split", choices=["all", "dev", "confirm"], default="all",
                    help="report only the development or the confirmation held-out subjects (fixed by seed)")
    ev.add_argument("--confirm-n", type=int, default=14)
    ev.add_argument("--confirm-seed", type=int, default=20261207)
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
        sfx = "_beh" if a.behavior else ""
        nested_outcomes(sources, targets, y_tests, families=tuple(a.families), max_train=a.max_train,
                        out_csv=a.out_dir / f"selector_outcomes_{tag}{sfx}.csv",
                        behavior_csv=(a.out_dir / f"selector_behavior_{tag}{sfx}.csv") if a.behavior else None)
        extra = " --behavior" if a.behavior else ""
        print(f"[done] now run: python -m src.selector_eval evaluate --tag {tag}{extra}")
    elif a.cmd == "evaluate":
        with np.load(a.out_dir / f"selector_descriptors_{a.tag}.npz") as f:
            subjects = f["subjects"].tolist()
            desc = {int(j): (dict(zip(FEATURES[:4], f["feats"][i].tolist())), f["log_ref"][i])
                    for i, j in enumerate(subjects)}
        sfx = "_beh" if a.behavior else ""
        with open(a.out_dir / f"selector_outcomes_{a.tag}{sfx}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        beh_rows = _load_behavior(a.out_dir / f"selector_behavior_{a.tag}{sfx}.csv") if a.behavior else None
        report = None
        if a.split != "all":
            dev, conf = confirm_split(sorted({int(r["held_out"]) for r in rows}), a.confirm_n, a.confirm_seed)
            report = dev if a.split == "dev" else conf
        # the subject numbering of the descriptors must match the outcome table
        out = evaluate(rows, desc, tuple(a.families), behavior_rows=beh_rows, report=report)
        out["split"] = a.split
        (a.out_dir / f"selector_summary_{a.tag}{sfx}_{a.split}.json").write_text(json.dumps(out, indent=2),
                                                                               encoding="utf-8")
        print(json.dumps(out, indent=2))
    else:
        with np.load(a.predictions) as f:
            preds = {k: f[k] for k in f.files}
        out = split_half_headroom(preds, tuple(a.families))
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
