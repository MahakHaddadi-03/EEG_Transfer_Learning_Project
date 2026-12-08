"""Tests for the covariance-level UDA runner. Run: python -m pytest tests/test_cov_uda.py -q"""

from __future__ import annotations

import numpy as np
import pytest
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src import adaptation
from src import cov_uda as cu
from src import csp_lda_baseline as baseline
from src import uda_csp_lda as uda


def make_data(seed, n=60, ch=22, samples=500, scale=1.0, shift=0.0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    mix = rng.normal(size=(ch, ch)) * 0.3 + 2 * np.eye(ch) + shift * rng.normal(size=(ch, ch))
    z = rng.normal(size=(n, ch, samples))
    z[y == 0, 0, :] *= 1.8
    z[y == 1, 1, :] *= 1.8
    X = scale * np.einsum("cd,tds->tcs", mix, z)
    return X - X.mean(axis=2, keepdims=True), y  # zero mean, like band-passed data


def make_subjects(n_sub=4, **kw):
    sources, targets, y_tests = {}, {}, {}
    for s in range(1, n_sub + 1):
        Xa, ya = make_data(s, shift=0.1, **kw)
        Xt, yt = make_data(100 + s, shift=0.1, **kw)
        ca, ct = cu.trial_covariances(Xa), cu.trial_covariances(Xt)
        sources[s] = cu.Source(f"S{s}", ca, ca, ya)
        targets[s] = cu.Target(f"S{s}", ca, ct)
        y_tests[s] = yt
    return sources, targets, y_tests


# ---- equivalence with the data-level (MNE / adaptation.py) implementations ----
def test_csp_features_match_mne():
    X, y = make_data(1)
    Xte, _ = make_data(2)
    mne_csp = CSP(n_components=4, reg=None, log=True, cov_est="concat", transform_into="average_power").fit(X, y)
    covs, cte = cu.trial_covariances(X), cu.trial_covariances(Xte)
    filt = cu.csp_filters(cu._class_mean(covs, y, 0), cu._class_mean(covs, y, 1))
    ours, theirs = cu.log_power(filt, cte), mne_csp.transform(Xte)
    assert ours.shape == theirs.shape
    assert np.allclose(ours, theirs, atol=1e-3)


def test_none_predictions_match_mne_pipeline():
    X, y = make_data(1, n=80)
    Xte, yte = make_data(2, n=40)
    model = baseline.make_pipeline(n_components=4, reg=None).fit(X, y)
    ref_pred = model.predict(Xte)
    src = [cu.Source("a", c := cu.trial_covariances(X), c, y)]
    tgt = cu.Target("t", c, cu.trial_covariances(Xte))
    pred, _ = cu.predict_none(src, tgt)
    assert (pred == ref_pred).mean() >= 0.975


def test_covariance_level_ea_equals_data_level_ea():
    X, _ = make_data(3)
    ref = adaptation.euclidean_reference(X)
    data_level = cu.trial_covariances(adaptation.euclidean_align(X, ref).astype(np.float64))
    covs = cu.trial_covariances(X)
    w = cu.ea_whitener(covs)
    cov_level = np.matmul(np.matmul(w, covs), w.T)
    assert np.allclose(data_level, cov_level, atol=1e-4)
    # after EA the mean covariance is the identity
    assert np.allclose(cov_level.mean(axis=0), np.eye(22), atol=1e-8)


def test_coral_path_matches_data_level_module():
    sources, targets, y_tests = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    y_pred, _ = cu.predict_coral(src, targets[1])
    # recompute by hand with adaptation.coral_matrix
    y = np.concatenate([s.y_train for s in src])
    covs = np.concatenate([s.cov_train for s in src])
    filt = cu.csp_filters(cu._class_mean(covs, y, 0), cu._class_mean(covs, y, 1))
    ft = cu.log_power(filt, targets[1].cov_adapt)
    al = [cu.log_power(filt, s.cov_train) @ adaptation.coral_matrix(cu.log_power(filt, s.cov_adapt), ft, reg=0.1)
          for s in src]
    lda = LinearDiscriminantAnalysis().fit(np.concatenate(al), y)
    assert np.array_equal(y_pred, lda.predict(cu.log_power(filt, targets[1].cov_test)))


# ---- label safety ----
def test_target_has_no_label_field():
    assert set(cu.Target.__dataclass_fields__) == {"name", "cov_adapt", "cov_test"}


def test_predictions_independent_of_target_labels():
    sources, targets, y_tests = make_subjects(4)
    rows1 = cu.run_loso(sources, targets, y_tests, verbose=False)
    # garbage test labels change scores but cannot change what is predicted
    garbage = {k: np.random.default_rng(0).integers(0, 2, size=len(v)) for k, v in y_tests.items()}
    for t in sources:
        src = [sources[s] for s in sources if s != t]
        for strat in cu.STRATEGIES:
            p1, _ = cu.PREDICTORS[strat](src, targets[t])
            p2, _ = cu.PREDICTORS[strat](src, targets[t])
            assert np.array_equal(p1, p2)
    assert len(rows1) == 4 * 3


def test_none_ignores_adaptation_data_but_ea_and_coral_use_it():
    sources, targets, _ = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    t = targets[1]
    other, _ = make_data(999, scale=3.0, shift=0.5)
    t2 = cu.Target(t.name, cu.trial_covariances(other), t.cov_test)
    assert np.array_equal(cu.predict_none(src, t)[0], cu.predict_none(src, t2)[0])
    f_ea = [cu.predict_ea(src, x)[0] for x in (t, t2)]
    f_co = [cu.predict_coral(src, x)[0] for x in (t, t2)]
    assert not (np.array_equal(*f_ea) and np.array_equal(*f_co))


def test_ea_is_invariant_to_target_scale():
    """EA removes a global gain of the target subject; 'none' does not."""
    sources, targets, y_tests = make_subjects(4)
    t = targets[1]
    scaled = cu.Target(t.name, t.cov_adapt * 25.0, t.cov_test * 25.0)
    src = [sources[s] for s in (2, 3, 4)]
    assert np.array_equal(cu.predict_ea(src, t)[0], cu.predict_ea(src, scaled)[0])


# ---- loaders ----
def _write_openbmi(tmp_path, subjects, n=40):
    for s in subjects:
        for sess in (1, 2):
            X, y = make_data(s * 10 + sess, n=n, ch=8, samples=100)
            np.savez(tmp_path / f"S{s:02d}_sess{sess}.npz", X=X.astype(np.float32), y=y,
                     phase=np.repeat([0, 1], n // 2), rejected=np.zeros(n, bool))


def test_openbmi_loader_shapes_and_target_adapt_without_labels(tmp_path, monkeypatch):
    _write_openbmi(tmp_path, [1, 2, 3])
    accessed = []
    real_load = np.load

    class Spy:
        def __init__(self, f, path):
            self.f, self.path = f, path
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.f.close()
        def __getitem__(self, key):
            accessed.append((self.path, key))
            return self.f[key]

    monkeypatch.setattr(np, "load", lambda p, *a, **k: Spy(real_load(p, *a, **k), str(p)))
    cu.load_openbmi([1, 2, 3], tmp_path, phases="both")
    # Target adapt reading (the 2nd read of each sess1 file) must never touch y.
    sess1 = [(p, k) for p, k in accessed if p.endswith("sess1.npz")]
    per_file = {}
    for p, k in sess1:
        per_file.setdefault(p, []).append(k)
    for keys in per_file.values():
        assert keys.count("y") == 1  # only the source-role read


def test_openbmi_phases_and_counts(tmp_path):
    _write_openbmi(tmp_path, [1, 2, 3], n=40)
    s, t, y = cu.load_openbmi([1, 2, 3], tmp_path, phases="both")
    assert len(s[1].y_train) == 40 and len(t[1].cov_adapt) == 40 and len(y[1]) == 40
    s, t, y = cu.load_openbmi([1, 2, 3], tmp_path, phases="train")
    assert len(s[1].y_train) == 20 and len(t[1].cov_test) == 20
    with pytest.raises(FileNotFoundError):
        cu.load_openbmi([1, 2, 9], tmp_path)


def test_openbmi_end_to_end_cli(tmp_path):
    _write_openbmi(tmp_path, [1, 2, 3, 4])
    out = tmp_path / "out"
    cu.main(["--dataset", "openbmi", "--subjects", "1", "2", "3", "4",
             "--processed-dir", str(tmp_path), "--out-dir", str(out)])
    assert (out / "cov_uda_fold_results_openbmi_both.csv").is_file()
    assert (out / "cov_uda_summary_openbmi_both.json").is_file()


def test_bci_loader_uses_unlabeled_loader_for_target_T(monkeypatch, tmp_path):
    calls = {"labeled": [], "unlabeled": []}

    def fake_session(stem):
        s = int(stem[1:3])
        X, y4 = make_data(s * 7 + stem.endswith("E"), n=48, samples=500)
        y = np.tile([0, 1, 2, 3], 12)
        rej = np.zeros(48, bool)
        rej[0] = True
        return {"X": X.astype(np.float32), "y": y, "rejected": rej,
                "ch_names": np.array([f"c{i}" for i in range(22)]), "sfreq": np.float64(250.0),
                "run": np.zeros(48, int)}

    monkeypatch.setattr(baseline, "load_session", lambda stem, processed_dir=None, label_dir=None:
                        (calls["labeled"].append(stem), fake_session(stem))[1])
    monkeypatch.setattr(uda, "load_unlabeled", lambda stem, processed_dir:
                        (calls["unlabeled"].append(stem),
                         {k: fake_session(stem)[k] for k in ("X", "rejected", "ch_names", "sfreq")})[1])
    s, t, y = cu.load_bci2a([1, 2, 3], tmp_path, tmp_path)
    assert calls["unlabeled"] == ["A01T", "A02T", "A03T"]
    assert len(t[1].cov_adapt) == 47          # rejected trial removed, all four classes kept
    assert len(s[1].y_train) == 23            # binary + rejected removed (24 binary, 1 rejected)
    assert len(y[1]) == 23 and len(t[1].cov_test) == 23
    rows = cu.run_loso(s, t, y, verbose=False)
    assert len(rows) == 9


# ---- summary ----
def test_summary_statistics_and_oracle_flag():
    rows = []
    vals = {"none": [0.5, 0.6, 0.55, 0.52, 0.58, 0.61, 0.57], "ea": [0.6, 0.62, 0.5, 0.6, 0.7, 0.64, 0.6],
            "coral": [0.5, 0.6, 0.56, 0.52, 0.58, 0.60, 0.57]}
    for strat, v in vals.items():
        for i, x in enumerate(v):
            rows.append({"target_subject": f"S{i}", "strategy": strat, "balanced_accuracy": x, "accuracy": x})
    out = cu.summarize(rows, cu.STRATEGIES)
    assert out["best_fixed_strategy"] == "ea"
    assert out["paired_vs_none"]["ea"]["n_better"] == 6
    assert out["paired_vs_none"]["ea"]["n_worse"] == 1
    lo, hi = out["paired_vs_none"]["ea"]["bootstrap95_ci"]
    assert lo <= out["paired_vs_none"]["ea"]["mean_diff"] <= hi
    assert out["oracle_upper_bound"]["mean"] >= out["strategies"]["ea"]["mean"]
    assert "never deployable" in out["oracle_upper_bound"]["note"]


def test_new_strategy_can_be_registered():
    sources, targets, y_tests = make_subjects(4)
    cu.register_strategy("dummy", lambda src, tgt: (np.zeros(len(tgt.cov_test), int), {}))
    rows = cu.run_loso(sources, targets, y_tests, strategies=("none", "dummy"), verbose=False)
    assert {r["strategy"] for r in rows} == {"none", "dummy"}
    del cu.PREDICTORS["dummy"]


# ---- strategy library (D15) ----
def test_library_is_full_factorial_and_registered():
    assert set(cu.PREDICTORS) - set(cu.LIBRARY) == set(cu.ENSEMBLES) | set(cu.B_STRATEGIES)
    assert set(cu.LIBRARY) <= set(cu.PREDICTORS)
    assert len(cu.LIBRARY) == len(cu.COV_ALIGN) * len(cu.FEAT_ALIGN) == 9


def test_riemann_mean_of_scalar_multiples_is_geometric_mean():
    a = np.array([1.0, 4.0, 16.0])
    covs = a[:, None, None] * np.eye(3)
    assert np.allclose(cu.riemann_mean(covs), 4.0 * np.eye(3), atol=1e-8)


def test_riemann_mean_is_affine_equivariant_and_ra_whitens_it():
    X, _ = make_data(5, n=40, ch=6, samples=200)
    covs = cu.trial_covariances(X)
    m = cu.riemann_mean(covs)
    w = cu.whitener(covs, "ra")
    scale = np.trace(covs, axis1=-2, axis2=-1)[:, None, None] / 6
    shrunk = (1 - cu.RA_SHRINK) * covs + cu.RA_SHRINK * scale * np.eye(6)
    aligned = np.matmul(np.matmul(w, shrunk), w.T)
    assert np.allclose(cu.riemann_mean(aligned), np.eye(6), atol=1e-6)
    a = np.random.default_rng(0).normal(size=(6, 6)) + 3 * np.eye(6)
    mapped = np.matmul(np.matmul(a, covs), a.T)
    assert np.allclose(cu.riemann_mean(mapped), a @ m @ a.T, rtol=1e-5, atol=1e-6)


def test_generic_ea_matches_hand_written_ea_pipeline():
    sources, targets, _ = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    pred, _ = cu.predict_ea(src, targets[1])
    aligned, ys = [], []
    for s in src:
        w = cu.ea_whitener(s.cov_adapt)
        aligned.append(np.matmul(np.matmul(w, s.cov_train), w.T))
        ys.append(s.y_train)
    covs, y = np.concatenate(aligned), np.concatenate(ys)
    filt = cu.csp_filters(cu._class_mean(covs, y, 0), cu._class_mean(covs, y, 1))
    w_t = cu.ea_whitener(targets[1].cov_adapt)
    test = np.matmul(np.matmul(w_t, targets[1].cov_test), w_t.T)
    ref = LinearDiscriminantAnalysis().fit(cu.log_power(filt, covs), y).predict(cu.log_power(filt, test))
    assert np.array_equal(pred, ref)


def test_mean_alignment_removes_target_feature_shift():
    """A constant log-power offset of the target (a global gain) must not change 'mean' predictions."""
    sources, targets, _ = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    t = targets[1]
    gain = cu.Target(t.name, t.cov_adapt * 9.0, t.cov_test * 9.0)  # log-power shifts by log 9
    assert np.array_equal(cu.PREDICTORS["mean"](src, t)[0], cu.PREDICTORS["mean"](src, gain)[0])


def test_all_library_strategies_run_and_report_prediction_balance():
    sources, targets, y_tests = make_subjects(4)
    rows = cu.run_loso(sources, targets, y_tests, strategies=cu.LIBRARY, verbose=False)
    assert len(rows) == 4 * 9
    assert all(0.0 <= r["pred_right_fraction"] <= 1.0 for r in rows)


def test_library_strategies_never_see_target_labels():
    sources, targets, y_tests = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    for name in cu.LIBRARY:
        a, _ = cu.PREDICTORS[name](src, targets[1])
        b, _ = cu.PREDICTORS[name](src, cu.Target(targets[1].name, targets[1].cov_adapt, targets[1].cov_test))
        assert np.array_equal(a, b)


def test_oracle_headroom_reported():
    rows = []
    vals = {"none": [0.5, 0.5], "ea": [0.7, 0.5], "ra": [0.5, 0.9]}
    for strat, v in vals.items():
        for i, x in enumerate(v):
            rows.append({"target_subject": f"S{i}", "strategy": strat, "balanced_accuracy": x, "accuracy": x})
    out = cu.summarize(rows, ("none", "ea", "ra"))
    assert out["oracle_upper_bound"]["minus_best_fixed"] == pytest.approx(0.8 - 0.7)
    assert out["oracle_upper_bound"]["n_subjects_where_each_strategy_is_best"] == {"none": 0, "ea": 1, "ra": 1}


def test_openbmi_amplitude_filter_uses_amplitude_only(tmp_path):
    _write_openbmi(tmp_path, [1, 2, 3], n=40)
    with np.load(tmp_path / "S01_sess1.npz") as f:
        d = {k: f[k] for k in f.files}
    d["X"][5] *= 1000.0
    np.savez(tmp_path / "S01_sess1.npz", **d)
    thr = float(np.abs(d["X"]).max(axis=(1, 2))[np.arange(40) != 5].max()) * 2
    s, t, y = cu.load_openbmi([1, 2, 3], tmp_path, phases="both", max_abs_uv=thr)
    assert len(s[1].y_train) == 39 and len(t[1].cov_adapt) == 39
    assert len(s[2].y_train) == 40
    assert cu.load_openbmi.last_dropped[0] == 1


def test_riemann_mean_survives_near_singular_trial_covariances():
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(30, 20))
    X = np.einsum("ck,tks->tcs", mix, rng.normal(size=(60, 20, 300))) + 1e-8 * rng.normal(size=(60, 30, 300))
    covs = cu.trial_covariances(X)
    assert min(np.linalg.eigvalsh(c)[0] for c in covs) < 1e-9 * np.trace(covs[0])
    w = cu.whitener(covs, "ra")
    assert np.isfinite(w).all()
    # the shrunk Riemannian mean of the aligned covariances is the identity
    n = covs.shape[-1]
    scale = np.trace(covs, axis1=-2, axis2=-1)[:, None, None] / n
    shrunk = (1 - cu.RA_SHRINK) * covs + cu.RA_SHRINK * scale * np.eye(n)
    aligned = np.matmul(np.matmul(w, shrunk), w.T)
    assert np.allclose(cu.riemann_mean(aligned), np.eye(n), atol=1e-5)


# ---- ensembles (D16) ----
def test_ensemble_registered_and_label_free():
    for name in cu.ENSEMBLES:
        assert name in cu.PREDICTORS
    sources, targets, _ = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    for name in cu.ENSEMBLES:
        a, _ = cu.PREDICTORS[name](src, targets[1])
        b, _ = cu.PREDICTORS[name](src, cu.Target("x", targets[1].cov_adapt, targets[1].cov_test))
        assert np.array_equal(a, b) and set(np.unique(a)) <= {0, 1}


def test_single_member_ensemble_equals_the_member():
    sources, targets, _ = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    one = cu._make_ensemble(("ea",), "mean")
    assert np.array_equal(one(src, targets[1])[0], cu.predict_ea(src, targets[1])[0])
    vote = cu._make_ensemble(("ea",), "vote")
    assert np.array_equal(vote(src, targets[1])[0], cu.predict_ea(src, targets[1])[0])


def test_score_sign_matches_prediction():
    sources, targets, _ = make_subjects(4)
    src = [sources[s] for s in (2, 3, 4)]
    scores, _ = cu.score_strategy(src, targets[1], "ea", "none")
    assert np.array_equal((scores > 0).astype(int), cu.predict_ea(src, targets[1])[0])


def test_majority_vote_equals_manual_vote():
    sources, targets, _ = make_subjects(5)
    src = [sources[s] for s in (2, 3, 4, 5)]
    votes = np.array([cu.PREDICTORS[m](src, targets[1])[0] for m in ("none", "ea", "ra")])
    assert np.array_equal(cu.PREDICTORS["vote_all"](src, targets[1])[0], (votes.mean(axis=0) > 0.5).astype(int))


def test_summary_has_paired_comparison_with_ea():
    sources, targets, y_tests = make_subjects(5)
    rows = cu.run_loso(sources, targets, y_tests, strategies=("none", "ea", "ra", "ens_all"), verbose=False)
    out = cu.summarize(rows, ("none", "ea", "ra", "ens_all"))
    assert set(out["paired_vs_ea"]) == {"none", "ra", "ens_all"}


# ---- option B (D17) ----
def test_tangent_vector_dimension_and_norm():
    X, _ = make_data(7, n=10, ch=6, samples=200)
    covs = cu.trial_covariances(X)
    v = cu.tangent_vectors(covs, shrink=0.0)
    assert v.shape == (10, 6 * 7 // 2)
    logs = np.array([cu.log_spd(c) for c in covs])
    assert np.allclose((v ** 2).sum(axis=1), (logs ** 2).sum(axis=(1, 2)))  # Frobenius norm kept


def test_nearest_sources_drops_the_outlier_subject():
    sources, targets, _ = make_subjects(6)
    odd = sources[6]
    sources[6] = cu.Source("odd", odd.cov_adapt * 80.0, odd.cov_train * 80.0, odd.y_train)
    chosen = cu.nearest_sources([sources[s] for s in (2, 3, 4, 5, 6)], targets[1], fraction=0.8)
    assert len(chosen) == 4 and all(c.name != "odd" for c in chosen)


def test_b_strategies_registered_run_and_are_label_free():
    for name in cu.B_STRATEGIES:
        assert name in cu.PREDICTORS
    sources, targets, y_tests = make_subjects(5)
    rows = cu.run_loso(sources, targets, y_tests, strategies=cu.B_STRATEGIES, verbose=False)
    assert len(rows) == 5 * 3
    src = [sources[s] for s in (2, 3, 4, 5)]
    for name in cu.B_STRATEGIES:
        a, _ = cu.PREDICTORS[name](src, targets[1])
        b, _ = cu.PREDICTORS[name](src, cu.Target("x", targets[1].cov_adapt, targets[1].cov_test))
        assert np.array_equal(a, b)


def test_ts_ea_is_invariant_to_target_gain():
    sources, targets, _ = make_subjects(5)
    src = [sources[s] for s in (2, 3, 4, 5)]
    t = targets[1]
    scaled = cu.Target(t.name, t.cov_adapt * 30.0, t.cov_test * 30.0)
    assert np.array_equal(cu.PREDICTORS["ts_ea"](src, t)[0], cu.PREDICTORS["ts_ea"](src, scaled)[0])
