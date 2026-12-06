"""Tests for the OpenBMI preprocessing. Run: python -m pytest tests/test_openbmi_preprocessing.py -q"""

from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.io as sio

from src import openbmi_preprocessing as ob

CHAN = np.array(["Fp1", "C3", "Cz", "C4", "Pz", "O1"], dtype=object)
CONFIG = ob.load_config(ob.DEFAULT_CONFIG)


def make_phase(seed, n_trials=10, gap=13000, start=5000, y_dec=None, names=None):
    rng = np.random.default_rng(seed)
    n = start + gap * n_trials + 5000
    y_dec = np.tile([1, 2], n_trials // 2) if y_dec is None else y_dec
    names = np.array(["right" if v == 1 else "left" for v in y_dec], dtype=object) if names is None else names
    return dict(
        x=rng.normal(size=(n, len(CHAN))) * 10, t=(start + gap * np.arange(n_trials) + 1).astype(np.int32),
        fs=1000.0, y_dec=y_dec, y_logic=np.zeros((2, n_trials), dtype=np.uint8), y_class=names,
        chan=CHAN, ival=np.array([0, 4000]), time_interval="x",
    )


def write_mat(path, train, test):
    sio.savemat(path, {"EEG_MI_train": train, "EEG_MI_test": test})


def test_labels_follow_class_names_and_report_mapping():
    y, mapping = ob.labels_from_struct(np.array([1, 2, 1]), np.array(["right", "left", "right"], dtype=object))
    assert y.tolist() == [1, 0, 1] and mapping == {1: "right", 2: "left"}


def test_labels_fail_when_codes_and_names_disagree():
    with pytest.raises(ValueError):
        ob.labels_from_struct(np.array([1, 1]), np.array(["right", "left"], dtype=object))
    with pytest.raises(ValueError):
        ob.labels_from_struct(np.array([1, 2]), np.array(["right", "foot"], dtype=object))
    with pytest.raises(ValueError):
        ob.labels_from_struct(np.array([1, 2, 1]), np.array(["right", "left"], dtype=object))


def test_bandpass_keeps_12hz_and_removes_50hz():
    fs = 1000.0
    t = np.arange(20000) / fs
    x = (np.sin(2 * np.pi * 12 * t) + np.sin(2 * np.pi * 50 * t))[:, None] * np.ones((1, 3))
    out = ob.bandpass(x, fs, 8.0, 30.0, chunk=2)
    core = out[:, 5000:15000]
    assert out.shape == (3, 20000) and out.dtype == np.float32
    assert np.abs(core).max() == pytest.approx(1.0, abs=0.1)  # only the 12 Hz part survives


def test_extract_epochs_uses_correct_indices_and_decimation():
    filtered = np.tile(np.arange(30000, dtype=np.float32), (2, 1))
    epochs = ob.extract_epochs(filtered, np.array([5000, 12000]), 1000.0, 0.5, 2.5, 250.0)
    assert epochs.shape == (2, 2, 500)
    assert epochs[0, 0, 0] == 5500 and epochs[0, 0, 1] == 5504 and epochs[0, 0, -1] == 5500 + 4 * 499
    assert epochs[1, 1, 0] == 12500


def test_extract_epochs_rejects_epochs_near_the_edges():
    filtered = np.zeros((1, 10000), dtype=np.float32)
    with pytest.raises(ValueError):
        ob.extract_epochs(filtered, np.array([1000]), 1000.0, 0.5, 2.5, 250.0)
    with pytest.raises(ValueError):
        ob.extract_epochs(filtered, np.array([9000]), 1000.0, 0.5, 2.5, 250.0)


def test_end_to_end_on_synthetic_file(tmp_path):
    path = tmp_path / "sess01_subj01_EEG_MI.mat"
    write_mat(path, make_phase(1), make_phase(2))
    result = ob.preprocess_session(path, CONFIG, expected_channels=6)
    assert result["X"].shape == (20, 6, 500) and result["X"].dtype == np.float32
    assert np.isfinite(result["X"]).all()
    assert np.bincount(result["y"]).tolist() == [10, 10]
    assert result["phase"].tolist() == [0] * 10 + [1] * 10
    assert float(result["sfreq"]) == 250.0 and not result["rejected"].any()
    assert result["cue_sample_1000hz"][0] == 5000  # t = 5001 (1-based) -> index 5000
    assert json.loads(str(result["label_mapping_json"]))["EEG_MI_train"] == {"1": "right", "2": "left"}
    row = ob.manifest_row(result)
    assert row["n_left_test"] == 5 and row["n_right_train"] == 5


def test_channel_mismatch_between_phases_fails(tmp_path):
    path = tmp_path / "sess01_subj01_EEG_MI.mat"
    test_phase = make_phase(2)
    test_phase["chan"] = np.array(["Fp1", "C4", "Cz", "C3", "Pz", "O1"], dtype=object)
    write_mat(path, make_phase(1), test_phase)
    with pytest.raises(ValueError):
        ob.preprocess_session(path, CONFIG, expected_channels=6)


def test_wrong_channel_count_and_bad_filename_fail(tmp_path):
    path = tmp_path / "sess01_subj01_EEG_MI.mat"
    write_mat(path, make_phase(1), make_phase(2))
    with pytest.raises(ValueError):
        ob.preprocess_session(path, CONFIG)  # default expects 62 channels
    other = tmp_path / "wrong_name.mat"
    write_mat(other, make_phase(1), make_phase(2))
    with pytest.raises(ValueError):
        ob.preprocess_session(other, CONFIG, expected_channels=6)


def test_find_file_supports_official_and_flat_layout(tmp_path):
    name = "sess02_subj03_EEG_MI.mat"
    with pytest.raises(FileNotFoundError):
        ob.find_file(tmp_path, 3, 2)
    (tmp_path / name).write_bytes(b"x")
    assert ob.find_file(tmp_path, 3, 2) == tmp_path / name
    nested = tmp_path / "session2" / "s3"
    nested.mkdir(parents=True)
    (nested / name).write_bytes(b"x")
    assert ob.find_file(tmp_path, 3, 2) == nested / name


def test_config_validation(tmp_path):
    bad = dict(CONFIG, h_freq_hz=200.0)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        ob.load_config(p)
