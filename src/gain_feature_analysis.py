"""Exploratory: do label-free subject features relate to which strategy is better?

Descriptive only (NOT a selection result): the per-subject outcomes come from the
ordinary LOSO table, where other subjects' labels were used as sources, so this
analysis must not be used to claim that a Selector works. The nested evaluation
in src.selector_eval is the leakage-free test.

Run from the project root:
    python -m src.gain_feature_analysis --results outputs/cov_uda_B/cov_uda_fold_results_openbmi_both.csv \
        --descriptors outputs/cov_uda_selector/selector_descriptors_openbmi_both.npz --a ts_ra --b ea
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from src import selector_eval as se


def load_results(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["target_subject"], {})[r["strategy"]] = float(r["balanced_accuracy"])
    return out


def load_descriptors(path: Path):
    with np.load(path) as f:
        subjects = [int(j) for j in f["subjects"]]
        feats = {j: dict(zip(se.FEATURES[:4], f["feats"][i].tolist())) for i, j in enumerate(subjects)}
        logs = {j: f["log_ref"][i] for i, j in enumerate(subjects)}
    return subjects, feats, logs


def analyse(results: dict, subjects, feats, logs, a: str, b: str, names: list[str]) -> dict:
    """Spearman correlation between each feature and BA(a) - BA(b) across subjects."""
    diff = np.array([results[n][a] - results[n][b] for n in names])
    table = {k: [] for k in se.FEATURES}
    for j in subjects:
        others = [logs[s] for s in subjects if s != j]
        vec = se.feature_vector(feats[j], logs[j], others)
        for k, v in zip(se.FEATURES, vec):
            table[k].append(float(v))
    out = {"n_subjects": len(names), "contrast": f"{a} minus {b}",
           "mean_diff": float(diff.mean()), "sd_diff": float(diff.std(ddof=1)),
           "n_a_better": int((diff > 0).sum()), "n_b_better": int((diff < 0).sum()), "features": {}}
    for k, v in table.items():
        rho, p = stats.spearmanr(v, diff)
        out["features"][k] = {"spearman_rho": float(rho), "p": float(p)}
    out["note"] = ("Exploratory/descriptive. Single-subject differences have a standard error of about 5 points, "
                   "so correlations are attenuated. With 5 features, use p < 0.01 as the bar for a notable link.")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--descriptors", type=Path, required=True)
    p.add_argument("--a", default="ts_ra")
    p.add_argument("--b", default="ea")
    a = p.parse_args(argv)
    results = load_results(a.results)
    subjects, feats, logs = load_descriptors(a.descriptors)
    # results use names like S01 / A01; map by order of subject id
    names = sorted(results)
    if len(names) != len(subjects):
        raise ValueError("number of subjects differs between results and descriptors")
    print(json.dumps(analyse(results, sorted(subjects), feats, logs, a.a, a.b, names), indent=2))


if __name__ == "__main__":
    main()
