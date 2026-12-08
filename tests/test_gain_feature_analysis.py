from __future__ import annotations

import numpy as np

from src import gain_feature_analysis as gfa
from src import selector_eval as se


def test_finds_a_planted_link_and_not_a_random_one(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    subjects = list(range(1, n + 1))
    feats = {j: {k: float(rng.normal()) for k in se.FEATURES[:4]} for j in subjects}
    logs = {j: np.eye(4) * 0.0 for j in subjects}
    names = [f"S{j:02d}" for j in subjects]
    results = {}
    for nm, j in zip(names, subjects):
        planted = 0.1 * feats[j]["log_trace"] + 0.01 * rng.normal()
        results[nm] = {"a": 0.6 + planted, "b": 0.6}
    out = gfa.analyse(results, subjects, feats, logs, "a", "b", names)
    assert out["features"]["log_trace"]["spearman_rho"] > 0.9
    assert abs(out["features"]["log_cond"]["spearman_rho"]) < 0.6
    assert out["n_a_better"] + out["n_b_better"] == n
