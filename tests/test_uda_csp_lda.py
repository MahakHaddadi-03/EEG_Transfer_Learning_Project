"""Tests for the UDA runner. Run: python -m pytest tests/test_uda_csp_lda.py -q"""

from __future__ import annotations

import numpy as np
import pytest

from src import csp_lda_baseline as baseline
from src import uda_csp_lda as uda


def fake_session(subject: int, is_T: bool, n=48):
    rng = np.random.default_rng(subject * 10 + (0 if is_T else 1))
    y = np.tile([0, 1, 2, 3], n // 4) if is_T else np.tile([0, 1, 2, 3], n // 4)
    mix = rng.normal(size=(22, 22)) * 0.3 + 2 * np.eye(22)
    noise = rng.normal(size=(n, 22, 500))
    noise[y == 0, 0, :] *= 1.8
    noise[y == 1, 1, :] *= 1.8
    X = np.einsum("cd,tds->tcs", mix, noise).astype(np.float32)
    rejected = np.zeros(n, dtype=bool)
    rejected[3] = True
    return {
        "X": X, "y": y, "rejected": rejected,
        "ch_names": np.array([f"EEG-{i}" for i in range(22)]),
        "sfreq": np.float64(250.0), "run": np.zeros(n, dtype=int),
    }


@pytest.fixture
def patched(monkeypatch):
    calls = {"labeled": [], "unlabeled": []}

    def fake_load_session(stem, processed_dir=None, label_dir=None):
        calls["labeled"].append(stem)
        return fake_session(int(stem[1:3]), stem.endswith("T"))

    def fake_load_unlabeled(stem, processed_dir):
        calls["unlabeled"].append(stem)
        s = fake_session(int(stem[1:3]), stem.endswith("T"))
        return {k: s[k] for k in ("X", "rejected", "ch_names", "sfreq")}

    monkeypatch.setattr(baseline, "load_session", fake_load_session)
    monkeypatch.setattr(uda, "load_unlabeled", fake_load_unlabeled)
    return calls


def test_target_T_is_loaded_only_without_labels(tmp_path, patched):
    uda.run_uda_loso(processed_dir=tmp_path, label_dir=tmp_path, output_dir=tmp_path / "o",
                     subjects=[1, 2, 3])
    assert patched["unlabeled"] == ["A01T", "A02T", "A03T"]
    # Per fold, the labeled loader must never be asked for the TARGET's T file.
    # Fold 1 loads A02T, A03T (sources) and A01E; fold order is deterministic.
    labeled = patched["labeled"]
    assert labeled[:3] == ["A02T", "A03T", "A01E"]
    assert labeled[3:6] == ["A01T", "A03T", "A02E"]
    assert labeled[6:9] == ["A01T", "A02T", "A03E"]


def test_load_unlabeled_does_not_return_labels(tmp_path):
    s = fake_session(1, True)
    np.savez(tmp_path / "A01T.npz", X=s["X"], y=s["y"], rejected=s["rejected"],
             ch_names=s["ch_names"], sfreq=s["sfreq"])
    out = uda.load_unlabeled("A01T", tmp_path)
    assert set(out) == {"X", "rejected", "ch_names", "sfreq"}


def test_none_strategy_reproduces_zero_shot_baseline(tmp_path, patched):
    rows, _ = uda.run_uda_loso(processed_dir=tmp_path, label_dir=tmp_path,
                               output_dir=tmp_path / "o", subjects=[1, 2, 3])
    base_rows, _ = baseline.run_loso(processed_dir=tmp_path, label_dir=tmp_path,
                                     output_dir=tmp_path / "b", subjects=[1, 2, 3])
    uda_none = {r["target_subject"]: r["accuracy"] for r in rows if r["strategy"] == "none"}
    for b in base_rows:
        assert uda_none[b["target_subject"]] == pytest.approx(b["accuracy"])


def test_all_strategies_run_and_write_outputs(tmp_path, patched):
    rows, summary = uda.run_uda_loso(processed_dir=tmp_path, label_dir=tmp_path,
                                     output_dir=tmp_path / "o", subjects=[1, 2, 3])
    assert len(rows) == 9
    assert {r["strategy"] for r in rows} == {"none", "ea", "coral"}
    assert all(0.0 <= r["accuracy"] <= 1.0 for r in rows)
    assert set(summary["paired_vs_none_accuracy"]) == {"ea", "coral"}
    assert (tmp_path / "o" / "uda_fold_results_rejected-exclude_reg-none.csv").exists()
    assert (tmp_path / "o" / "uda_summary_rejected-exclude_reg-none.json").exists()
    # The same test trials are scored for every strategy.
    for s in ("ea", "coral"):
        assert {r["n_test_trials"] for r in rows if r["strategy"] == s} == \
               {r["n_test_trials"] for r in rows if r["strategy"] == "none"}


def test_adaptation_mask_depends_only_on_rejected_flag():
    rej = np.array([False, True, False])
    assert uda.adaptation_mask(rej, "exclude").tolist() == [True, False, True]
    assert uda.adaptation_mask(rej, "include").tolist() == [True, True, True]
    with pytest.raises(ValueError):
        uda.adaptation_mask(rej, "maybe")


def test_invalid_strategy_and_too_few_subjects(tmp_path):
    with pytest.raises(ValueError):
        uda.run_uda_loso(output_dir=tmp_path, subjects=[1, 2, 3], strategies=["dann"])
    with pytest.raises(ValueError):
        uda.run_uda_loso(output_dir=tmp_path, subjects=[1, 2])
