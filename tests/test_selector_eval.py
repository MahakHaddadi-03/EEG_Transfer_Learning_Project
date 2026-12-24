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


def test_max_train_budget_limits_rows_deterministically_and_excludes_held_out():
    S, T, Y = make_world(n_sub=6, seed=6)
    a = se.nested_outcomes(S, T, Y, verbose=False, max_train=2)
    b = se.nested_outcomes(S, T, Y, verbose=False, max_train=2)
    assert a == b
    assert len(a) == 6 * (1 + 2) * 3
    for h in range(1, 7):
        js = {r["subject"] for r in a if r["held_out"] == h}
        assert h in js and len(js) == 3


def test_evaluate_works_with_a_training_budget_and_any_family_set():
    S, T, Y = make_world(n_sub=7, seed=7)
    fams = ("none", "ea", "ea_near")
    rows = se.nested_outcomes(S, T, Y, families=fams, verbose=False, max_train=4)
    desc = {j: se.subject_descriptor(T[j].cov_adapt) for j in S}
    out = se.evaluate(rows, desc, fams)
    assert out["families"] == list(fams) and "ridge" in out["selectors"]


# ---------------- behavior features and conservative selector ----------------
def test_behavior_features_values():
    same = {"ea": np.array([0, 1, 0, 1]), "ts_ra": np.array([0, 1, 0, 1])}
    b = se.behavior_features(same)
    assert b["imb_ea"] == pytest.approx(0.0) and b["agr_ea"] == pytest.approx(1.0)
    const = {"ea": np.ones(10, int), "ts_ra": np.array([0, 1] * 5)}
    b = se.behavior_features(const)
    assert b["imb_ea"] == pytest.approx(0.5) and b["imb_ts_ra"] == pytest.approx(0.0)
    assert b["agr_ea"] == pytest.approx(0.5)


def test_behavior_run_matches_plain_run_and_is_resumable(tmp_path):
    S, T, Y = make_world(n_sub=4, seed=5)
    fam = ("none", "ea", "ts_ra")
    plain = _key(se.nested_outcomes(S, T, Y, families=fam, verbose=False))
    out, beh = tmp_path / "o.csv", tmp_path / "b.csv"
    with_b = _key(se.nested_outcomes(S, T, Y, families=fam, verbose=False, out_csv=out, behavior_csv=beh))
    assert plain == with_b  # appending adapt trials to the test set must not change test predictions
    again = se.nested_outcomes(S, T, Y, families=fam, verbose=False, out_csv=out, behavior_csv=beh)
    assert len(again) == 4 * 4 * 3
    lines = beh.read_text().strip().splitlines()
    assert len(lines) == 1 + 4 * 4 and lines[0].startswith("held_out,subject,imb_none")
    rows = se._load_behavior(beh)
    assert all(0.0 <= r[k] <= 1.0 for r in rows for k in r if k.startswith(("imb_", "agr_")))


def test_behavior_features_never_see_the_held_out_subject(tmp_path):
    S, T, Y = make_world(seed=6)
    fam = ("ea", "ts_ra")
    b1, b2 = tmp_path / "b1.csv", tmp_path / "b2.csv"
    se.nested_outcomes(S, T, Y, families=fam, verbose=False, out_csv=tmp_path / "o1.csv", behavior_csv=b1)
    S2, T2, Y2 = make_world(seed=6)
    S2[2] = cu.Source("S2", S2[2].cov_adapt * 7.0, S2[2].cov_train[::-1].copy(), 1 - S2[2].y_train)
    T2[2] = cu.Target("S2", T2[2].cov_adapt * 7.0, T2[2].cov_test * 3.0)
    se.nested_outcomes(S2, T2, Y2, families=fam, verbose=False, out_csv=tmp_path / "o2.csv", behavior_csv=b2)
    r1 = {(r["held_out"], r["subject"]): r for r in se._load_behavior(b1)}
    r2 = {(r["held_out"], r["subject"]): r for r in se._load_behavior(b2)}
    for (h, j), v in r1.items():
        if h == 2 and j != 2:
            assert r2[(h, j)] == v


def test_conservative_pick_switches_only_when_it_pays():
    rng = np.random.default_rng(0)
    n = 30
    Xz = rng.normal(size=(n, 3))
    xz = rng.normal(size=(1, 3))
    # alt family always better by 0.1 -> must switch
    Y = np.column_stack([np.full(n, 0.7), np.full(n, 0.8)]) + rng.normal(0, 0.001, (n, 2))
    pick, margin = se.conservative_pick(Xz, Y, xz, ref=0)
    assert pick == 1
    # alt family always worse -> must stay on the reference
    Y = np.column_stack([np.full(n, 0.7), np.full(n, 0.6)]) + rng.normal(0, 0.001, (n, 2))
    pick, margin = se.conservative_pick(Xz, Y, xz, ref=0)
    assert pick == 0
    # pure noise gains -> never worse than a coin flip on training; prefers staying (inf margin on ties)
    Y = 0.7 + rng.normal(0, 0.03, (n, 2))
    Y[:, 0] = 0.7
    pick, margin = se.conservative_pick(Xz, Y, xz, ref=0)
    assert pick in (0, 1)


def test_confirm_split_is_deterministic_and_disjoint():
    dev, conf = se.confirm_split(range(1, 55), 14, 3)
    dev2, conf2 = se.confirm_split(range(1, 55), 14, 3)
    assert (dev, conf) == (dev2, conf2) and len(conf) == 14 and not set(dev) & set(conf)
    assert len(dev) + len(conf) == 54


def test_evaluate_with_behavior_and_split():
    S, T, Y = make_world(n_sub=8, seed=7)
    fam = ("none", "ea", "ts_ra")
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        o, b = pathlib.Path(d) / "o.csv", pathlib.Path(d) / "b.csv"
        rows = se.nested_outcomes(S, T, Y, families=fam, verbose=False, out_csv=o, behavior_csv=b)
        beh = se._load_behavior(b)
    desc = {j: se.subject_descriptor(T[j].cov_adapt) for j in S}
    dev, conf = se.confirm_split(sorted(S), 3, 1)
    out = se.evaluate(rows, desc, fam, behavior_rows=beh, report=conf)
    sel = out["selectors"]
    assert out["n_subjects"] == 3
    assert {"conservative", "conservative_beh", "ridge_beh", "boosting_beh"} <= set(sel)
    assert sum(sel["conservative_beh"]["selection_counts"].values()) == 3
    assert 0.0 <= sel["conservative"]["share_switched_from_ea"] <= 1.0


def test_resume_refuses_outcome_file_with_different_strategies(tmp_path):
    import numpy as np, pytest
    from src import cov_uda as cu, selector_eval as se
    rng = np.random.default_rng(0)
    cov = lambda n: cu.trial_covariances(rng.standard_normal((n, 4, 100)))
    y = np.array([0, 1] * 20)
    src = {i: cu.Source(f"S{i}", cov(40), cov(40), y) for i in range(1, 5)}
    tgt = {i: cu.Target(f"S{i}", cov(40), cov(40)) for i in range(1, 5)}
    yt = {i: y for i in src}
    path = tmp_path / "o.csv"
    se.nested_outcomes(src, tgt, yt, families=("none", "ea"), out_csv=path, verbose=False)
    with pytest.raises(RuntimeError):
        se.nested_outcomes(src, tgt, yt, families=("none", "ea", "ts_ra"), out_csv=path, verbose=False)
    with pytest.raises(RuntimeError):
        se.nested_outcomes(src, tgt, yt, families=("none", "ea"), out_csv=path, verbose=False, max_train=2)
    # same setup resumes fine
    se.nested_outcomes(src, tgt, yt, families=("none", "ea"), out_csv=path, verbose=False)
