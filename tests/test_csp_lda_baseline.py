"""Stage 4 CSP+LDA baseline tests.

Run from the project root: python -m pytest tests/test_csp_lda_baseline.py -q
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from src import csp_lda_baseline as baseline


def make_session(seed: int, *, n_trials: int = 24, n_channels: int = 22) -> dict:
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n_trials // 2)
    X = rng.normal(size=(n_trials, n_channels, 500)).astype(np.float32)
    # Give the two classes a simple spatial difference for a stable CSP test.
    X[y == 0, 0, :] += 0.8
    X[y == 1, 1, :] += 0.8
    rejected = np.zeros(n_trials, dtype=bool)
    rejected[0] = True
    return {
        "X": X,
        "y": y,
        "rejected": rejected,
        "ch_names": np.array([f"EEG-{i}" for i in range(n_channels)]),
        "sfreq": np.float64(250.0),
        "run": np.zeros(n_trials, dtype=int),
    }


def test_make_trial_mask_filters_classes_and_rejected():
    session = {
        "y": np.array([0, 1, 2, 3, 0, 1]),
        "rejected": np.array([False, False, False, False, True, True]),
    }
    assert baseline.make_trial_mask(session, rejected_policy="exclude").tolist() == [
        True, True, False, False, False, False
    ]
    assert baseline.make_trial_mask(session, rejected_policy="include").tolist() == [
        True, True, False, False, True, True
    ]


def test_make_trial_mask_rejects_invalid_policy():
    with pytest.raises(ValueError):
        baseline.make_trial_mask({"y": np.array([0]), "rejected": np.array([False])},
                                 rejected_policy="maybe")


def test_pipeline_is_csp_then_lda_and_fits_synthetic_data():
    model = baseline.make_pipeline(n_components=2, reg=None)
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["csp", "lda"]
    session = make_session(10)
    model.fit(session["X"], session["y"])
    predictions = model.predict(session["X"])
    assert predictions.shape == session["y"].shape
    assert set(np.unique(predictions)).issubset({0, 1})


def test_run_loso_never_loads_target_T_and_writes_outputs(tmp_path, monkeypatch):
    calls = []

    def fake_load_session(stem, processed_dir=None, label_dir=None):
        calls.append(stem)
        subject = int(stem[1:3])
        if stem.endswith("T"):
            return make_session(subject)
        return make_session(subject + 100)

    monkeypatch.setattr(baseline, "load_session", fake_load_session)
    rows, summary = baseline.run_loso(
        processed_dir=tmp_path,
        label_dir=tmp_path,
        output_dir=tmp_path / "out",
        subjects=[1, 2],
        rejected_policy="exclude",
        reg=None,
    )
    assert len(rows) == 2
    assert "A01T" in calls and "A02T" in calls
    # For each fold, only the other subject's T and target subject's E are loaded.
    assert calls.count("A01T") == 1
    assert calls.count("A02T") == 1
    assert calls.count("A01E") == 1
    assert calls.count("A02E") == 1
    assert summary["n_subjects"] == 2
    assert (tmp_path / "out" / "fold_results_rejected-exclude_reg-none.csv").is_file()
    assert (tmp_path / "out" / "summary_rejected-exclude_reg-none.json").is_file()


def test_channel_order_mismatch_fails(tmp_path, monkeypatch):
    def fake_load_session(stem, processed_dir=None, label_dir=None):
        session = make_session(int(stem[1:3]))
        if stem == "A02T":
            session["ch_names"] = session["ch_names"][::-1]
        return session

    monkeypatch.setattr(baseline, "load_session", fake_load_session)
    with pytest.raises(ValueError, match="Channel names/order mismatch"):
        baseline.run_loso(
            processed_dir=tmp_path,
            label_dir=tmp_path,
            output_dir=tmp_path / "out",
            subjects=[1, 2],
        )


def test_pipeline_oas_regularization_fits_synthetic_data():
    model = baseline.make_pipeline(n_components=4, reg="oas")
    session = make_session(11)
    model.fit(session["X"], session["y"])
    assert model.predict(session["X"]).shape == session["y"].shape
