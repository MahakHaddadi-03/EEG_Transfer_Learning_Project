"""Checks for Stage 3 preprocessing. Writes nothing.

Part 1 uses synthetic signals. Part 2 checks the saved files in
data/processed/bci2a, so run "python -m src.preprocessing" first.

Run from the project root:
    python -m tests.test_preprocessing
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np
from scipy.signal import welch

from src import data_loading as dl
from src import preprocessing as pp

ROOT = pp.PROJECT_ROOT
INVENTORY = ROOT / "data" / "metadata" / "bci2a_inventory.csv"
EXPECTED_STEMS = [f"A0{s}{x}" for s in range(1, 10) for x in "ET"]


def amplitude(signal: np.ndarray, freq: float, fs: float) -> float:
    """Amplitude of one frequency in a signal."""
    t = np.arange(signal.size) / fs
    return 2 * abs(np.mean(signal * np.exp(-2j * np.pi * freq * t)))


def check_synthetic() -> list[str]:
    failures = []
    fs = 250.0
    t = np.arange(int(40 * fs)) / fs
    signal = sum(np.sin(2 * np.pi * f * t) for f in (2.0, 20.0, 45.0))
    data = np.tile(signal, (2, 1))
    gap = (int(20 * fs), int(20 * fs) + 100)
    data[:, gap[0] : gap[1]] = -1600.0

    out = pp.filter_by_segments(data, [gap], fs, 8.0, 30.0)
    middle = out[0, int(5 * fs) : int(15 * fs)]
    if not 0.95 < amplitude(middle, 20.0, fs) < 1.05:
        failures.append("20 Hz was not preserved")
    for f in (2.0, 45.0):
        if amplitude(middle, f, fs) > 0.02:
            failures.append(f"{f} Hz was not removed")
    if np.abs(out).max() > 10:
        failures.append("gap values leaked into the filtered signal")

    epochs = pp.extract_epochs(data, np.array([1000]), [gap], fs, 0.5, 2.5)
    if epochs.shape != (1, 2, 500):
        failures.append(f"epoch shape is {epochs.shape}")
    elif not np.array_equal(epochs[0], data[:, 1125:1625].astype(np.float32)):
        failures.append("epoch does not start 0.5 s after the cue")
    try:
        pp.extract_epochs(data, np.array([gap[0] - 200]), [gap], fs, 0.5, 2.5)
        failures.append("an epoch overlapping a gap was accepted")
    except ValueError:
        pass
    return failures


def check_file(stem: str, config: dict, inventory: dict) -> list[str]:
    path = ROOT / config["output_dir"] / f"{stem}.npz"
    if not path.is_file():
        return ["processed file is missing"]
    with np.load(path) as saved:  # allow_pickle stays False
        X, y = saved["X"], saved["y"]
        rejected, run = saved["rejected"], saved["run"]
        ch_names = [str(c) for c in saved["ch_names"]]
        stored_hash = str(saved["source_sha256"])
        stored_config = json.loads(str(saved["config_json"]))
        delay = (saved["cue_sample"] - saved["trial_start_sample"]) / saved["sfreq"]
        fs = float(saved["sfreq"])

    failures = []
    n_samples = int(
        round((config["tmax_after_cue_s"] - config["tmin_after_cue_s"]) * fs)
    )
    if X.shape != (288, 22, n_samples):
        failures.append(f"X shape is {X.shape}")
    if not np.isfinite(X).all():
        failures.append("X has NaN or infinite values")
    if (X.std(axis=2) == 0).any():
        failures.append("at least one channel is flat in a trial")
    if len(ch_names) != 22 or any("eog" in c.lower() for c in ch_names):
        failures.append(f"unexpected channels: {ch_names}")
    if np.abs(delay - 2.0).max() > 0.05:
        failures.append("cue is not 2 s after trial start")
    if stem.endswith("T"):
        counts = [int((y == k).sum()) for k in range(4)]
        if counts != [72, 72, 72, 72]:
            failures.append(f"class counts are {counts}")
    elif not (y == -1).all():
        failures.append("E file should have only unlabeled trials (-1)")
    if len(y) != 288 or len(rejected) != 288 or len(run) != 288:
        failures.append("y, rejected or run do not have 288 entries")
    if np.bincount(run).tolist() != [48] * 6:
        failures.append(f"trials per run are {np.bincount(run).tolist()}")
    expected_rejected = int(inventory[f"{stem}.gdf"]["rejected_count"])
    if int(rejected.sum()) != expected_rejected:
        failures.append(f"rejected {int(rejected.sum())} != {expected_rejected}")
    if stored_config != config:
        failures.append("file was made with a different config")
    if stored_hash != dl._sha256(ROOT / config["raw_dir"] / f"{stem}.gdf"):
        failures.append("raw file differs from the one that was processed")

    # Filter sanity check: very little power above the pass band.
    freqs, power = welch(X, fs=fs, nperseg=min(250, X.shape[2]), axis=-1)
    mean_power = power.mean(axis=(0, 1))
    inside = mean_power[(freqs >= 10) & (freqs <= 25)].mean()
    above = mean_power[(freqs >= 45) & (freqs <= 60)].mean()
    if not above < 0.01 * inside:
        failures.append("power at 45-60 Hz is too high for an 8-30 Hz filter")
    return failures


def main() -> None:
    total = 0
    problems = check_synthetic()
    print("[synthetic]", "ok" if not problems else problems)
    total += len(problems)

    config = pp.load_config(pp.DEFAULT_CONFIG)
    with open(INVENTORY, newline="", encoding="utf-8") as f:
        inventory = {row["file_name"]: row for row in csv.DictReader(f)}

    for stem in EXPECTED_STEMS:
        try:
            problems = check_file(stem, config, inventory)
        except Exception as error:  # report and continue with the next file
            problems = [f"{type(error).__name__}: {error}"]
        print(f"[{stem}]", "ok" if not problems else problems)
        total += len(problems)

    if total:
        print(f"\n{total} CHECK(S) FAILED")
        sys.exit(1)
    print(f"\nALL CHECKS PASSED (synthetic + {len(EXPECTED_STEMS)} files)")


if __name__ == "__main__":
    main()
