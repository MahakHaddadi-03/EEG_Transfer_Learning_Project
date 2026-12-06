"""Tests for the nested Selector experiment. Run: python -m pytest tests/test_selector_eval.py -q"""

from __future__ import annotations

import numpy as np
import pytest

from src import cov_uda as cu
from src import selector_eval as se


def make_world(n_sub=6, ch=8, samples=200, seed=0):
    rng = np.random.default_rng(seed)
    S, T, Y = {}, {}, {}
    for s in range(1, n_sub + 1):
        A = rng.normal(size=(ch, ch)) * 0.3 + np.eye(ch) * rng.uniform(0.5, 3)

        def mk():
            y = np.tile([0, 1], 30)
            z = rng.normal(size=(60, ch, samples))
            z[y == 0, 0] *= 1.6
            z[y == 1, 1] *= 1.6
            return cu.trial_covariances(np.einsum("cd,tds->tcs", A, z)), y

        c1, y1 = mk()
        c2, y2 = mk()
        S[s] = cu.Source(f"S{s}", c1, c1, y1)
        T[s] = cu.Target(f"S{s}", c1, c2)
        Y[s] = y2
    return S, T, Y


def _key(rows):
    return {(r["held_out"], r["subject"], r["strategy"]): r["ba"] for r in rows}


def test_nested_outcomes_of_training_subjects_never_see_the_held_out_subject(tmp_path):
    S, T, Y = make_world(seed=1)
    base = _key(se.nested_outcomes(S, T, Y, verbose=False))
    # destroy everything about subject 2 (labels, covariances, test data)
    S2, T2, Y2 = make_world(seed=1)
    rng = np.random.default_rng(99)
    S2[2] = cu.Source("S2", S2[2].cov_adapt * 7.0, S2[2].cov_train[::-1].copy(), 1 - S2[2].y_train)
    T2[2] = cu.Target("S2", T2[2].cov_adapt * 7.0, T2[2].cov_test * 3.0)
    Y2[2] = rng.integers(0, 2, size=len(Y2[2]))
    changed = _key(se.nested_outcomes(S2, T2, Y2, verbose=False))
    for (h, j, strat), v in base.items():
        if h == 2 and j != 2:
            assert changed[(h, j, strat)] == v  # training outcomes for held-out 2: identical
    assert any(changed[k] != base[k] for k in base if k[0] != 2 and k[1] == 2)  # sanity: it matters elsewhere


def test_resume_does_not_recompute_or_duplicate(tmp_path):
    S, T, Y = make_world(n_sub=4, seed=2)
    path = tmp_path / "o.csv"
    first = se.nested_outcomes(S, T, Y, out_csv=path, verbose=False)
    again = se.nested_outcomes(S, T, Y, out_csv=path, verbose=False)
    assert len(first) == len(again) == 4 * 4 * 3
    assert len(path.read_text().strip().splitlines()) == 1 + 4 * 4 * 3


def test_descriptor_features_and_distance():
    S, T, Y = make_world(seed=3)
    feats, log_ref = se.subject_descriptor(T[1].cov_adapt)
    assert set(feats) == set(se.FEATURES[:4]) and all(np.isfinite(list(feats.values())))
    assert log_ref.shape == (8, 8)
    v = se.feature_vector(feats, log_ref, [log_ref])
    assert v[-1] == pytest.approx(0.0)  # distance to itself


def test_evaluate_runs_and_reports_headroom_honestly():
    S, T, Y = make_world(n_sub=7, seed=4)
    rows = se.nested_outcomes(S, T, Y, verbose=False)
    desc = {j: se.subject_descriptor(T[j].cov_adapt) for j in S}
    out = se.evaluate(rows, desc)
    sel = out["selectors"]
    assert {"fixed_none", "fixed_ea", "fixed_ra", "fixed_best_train", "ridge", "boosting",
            "oracle", "random_expected"} <= set(sel)
    assert sel["oracle"]["mean_ba"] >= max(sel[f"fixed_{f}"]["mean_ba"] for f in se.FAMILIES) - 1e-12
    assert sum(sel["ridge"]["selection_counts"].values()) == 7
    assert "diff_vs_fixed_ea" in sel["ridge"] and "bootstrap95_ci_vs_fixed_ea" in sel["ridge"]


def test_split_half_headroom_zero_when_strategies_identical_and_positive_when_distinct():
    rng = np.random.default_rng(0)
    preds = {}
    for subj in ("S1", "S2", "S3"):
        y = np.tile([0, 1], 50)
        p = np.where(rng.random(100) < 0.7, y, 1 - y)
        preds[f"{subj}|true"] = y
        for f in se.FAMILIES:
            preds[f"{subj}|{f}"] = p.copy()
    out = se.split_half_headroom(preds, n_rep=10)
    assert out["split_half_oracle_minus_best_fixed"] == pytest.approx(0.0)
    # now one strategy is clearly better for S1 and another for S2: choosing helps
    for subj, good in (("S1", "none"), ("S2", "ra"), ("S3", "ea")):
        y = preds[f"{subj}|true"]
        for f in se.FAMILIES:
            acc = 0.95 if f == good else 0.55
            preds[f"{subj}|{f}"] = np.where(rng.random(100) < acc, y, 1 - y)
    out = se.split_half_headroom(preds, n_rep=20)
    assert out["split_half_oracle_minus_best_fixed"] > 0.1


def test_predictions_can_be_saved_by_the_runner(tmp_path):
    S, T, Y = make_world(n_sub=4, seed=5)
    preds = {}
    cu.run_loso(S, T, Y, strategies=("none", "ea"), verbose=False, predictions=preds)
    assert set(preds) == {(f"S{i}", s) for i in range(1, 5) for s in ("none", "ea")}
    assert all(len(yt) == len(yp) for yt, yp in preds.values())
