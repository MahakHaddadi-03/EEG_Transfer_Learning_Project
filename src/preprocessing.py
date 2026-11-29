"""Stage 3: preprocessing of BCI Competition IV 2a GDF files.

For every file, independently of all other files:
1. keep the 22 EEG channels (EOG is removed by name),
2. band-pass filter each continuous segment between the missing-value gaps,
3. cut one epoch per trial relative to the cue,
4. keep every trial and store a "rejected" flag (code 1023).

No statistics are shared between files or subjects, nothing is normalised or
aligned, and raw files are only read. Settings come from
configs/preprocessing_bci2a.json.

Run from the project root:
    python -m src.preprocessing
    python -m src.preprocessing --only A01T
    python -m src.preprocessing --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

from src import data_loading as dl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocessing_bci2a.json"

EOG_CHANNELS = ("EOG-left", "EOG-central", "EOG-right")
N_EEG_CHANNELS = 22
# Channels whose position is named in the GDF header: {name: index}
KNOWN_POSITIONS = {"EEG-Fz": 0, "EEG-C3": 7, "EEG-Cz": 9, "EEG-C4": 11, "EEG-Pz": 19}
GAP_LENGTH_SAMPLES = 100  # documented number of missing values between runs
# Class label stored in y. Cue 783 (unknown, E files) is stored as -1.
CUE_TO_LABEL = {769: 0, 770: 1, 771: 2, 772: 3, 783: -1}


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if not 0 < config["l_freq_hz"] < config["h_freq_hz"]:
        raise ValueError("Config needs 0 < l_freq_hz < h_freq_hz")
    if not config["tmin_after_cue_s"] < config["tmax_after_cue_s"]:
        raise ValueError("Config needs tmin_after_cue_s < tmax_after_cue_s")
    return config


def eeg_channel_indices(ch_names: list[str]) -> list[int]:
    """Indices of the 22 EEG channels. Fails if the layout is unexpected."""
    missing_eog = [c for c in EOG_CHANNELS if c not in ch_names]
    if missing_eog:
        raise ValueError(f"Expected EOG channels not found: {missing_eog}")
    picks = [i for i, c in enumerate(ch_names) if c not in EOG_CHANNELS]
    names = [ch_names[i] for i in picks]
    if len(names) != N_EEG_CHANNELS:
        raise ValueError(f"Expected {N_EEG_CHANNELS} EEG channels, got {len(names)}")
    for name, index in KNOWN_POSITIONS.items():
        if names[index] != name:
            raise ValueError(f"Channel {index} is {names[index]!r}, expected {name!r}")
    return picks


def event_samples(raw, code: int) -> np.ndarray:
    """Sorted sample indices of all annotations with the given code."""
    fs = raw.info["sfreq"]
    pairs = zip(raw.annotations.onset, raw.annotations.description)
    return np.array(
        sorted(int(round(o * fs)) for o, d in pairs if str(d) == str(code)), dtype=int
    )


def find_gaps(data: np.ndarray, run_markers: np.ndarray) -> list[tuple[int, int]]:
    """Find the missing-value gaps between runs as (start, end) with end excluded.

    MNE returns these samples as the minimum value of every channel at once
    (checked in the Stage 2 notebook), so data must contain all 25 channels.
    Fails if the gaps do not look like the ones seen in the inspection.
    """
    mins = data.min(axis=1, keepdims=True)
    mask = np.all(data == mins, axis=0)
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    gaps = [
        (int(s), int(e))
        for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]
    if len(gaps) != len(run_markers) - 1:
        raise ValueError(
            f"Found {len(gaps)} gaps for {len(run_markers)} run markers "
            f"(expected {len(run_markers) - 1})"
        )
    for start, end in gaps:
        if end - start != GAP_LENGTH_SAMPLES:
            raise ValueError(f"Gap at sample {start} has length {end - start}")
        if not np.any((run_markers >= start) & (run_markers <= end)):
            raise ValueError(f"Gap at sample {start} is not next to a run marker")
    return gaps


def filter_by_segments(
    data: np.ndarray,
    gaps: list[tuple[int, int]],
    fs: float,
    l_freq: float,
    h_freq: float,
) -> np.ndarray:
    """Band-pass each segment between gaps separately. Gap samples become 0.

    Zero-phase FIR filter (MNE default design). Filtering segment by segment
    keeps the very large gap values out of the filtered signal.
    """
    filtered = np.zeros_like(data)
    starts = [0] + [end for _, end in gaps]
    ends = [start for start, _ in gaps] + [data.shape[1]]
    for start, end in zip(starts, ends):
        if end <= start:
            continue
        filtered[:, start:end] = mne.filter.filter_data(
            data[:, start:end],
            sfreq=fs,
            l_freq=l_freq,
            h_freq=h_freq,
            method="fir",
            phase="zero",
            fir_design="firwin",
            verbose="error",
        )
    return filtered


def build_trial_table(raw) -> dict:
    """One row per trial: start sample, cue sample, label, rejected flag, run."""
    starts = event_samples(raw, dl.TRIAL_START_CODE)
    rejects = event_samples(raw, dl.REJECT_CODE)
    run_markers = event_samples(raw, dl.RUN_MARKER_CODE)
    if not np.isin(rejects, starts).all():
        raise ValueError("A 1023 marker does not match any trial start")

    cue_events = sorted(
        (int(sample), code)
        for code in CUE_TO_LABEL
        for sample in event_samples(raw, code)
    )
    if len(cue_events) != len(starts):
        raise ValueError(f"{len(starts)} trial starts but {len(cue_events)} cues")

    cues, labels = [], []
    next_starts = list(starts[1:]) + [raw.n_times]
    for (cue, code), start, next_start in zip(cue_events, starts, next_starts):
        if not start < cue < next_start:
            raise ValueError(f"Cue at sample {cue} does not belong to trial at {start}")
        cues.append(cue)
        labels.append(CUE_TO_LABEL[code])

    # Number only the runs that contain trials: 0, 1, ... (the EOG runs have none).
    marker_of_trial = np.searchsorted(run_markers, starts, side="right")
    _, run = np.unique(marker_of_trial, return_inverse=True)

    return {
        "trial_start_sample": starts,
        "cue_sample": np.array(cues, dtype=int),
        "y": np.array(labels, dtype=np.int64),
        "rejected": np.isin(starts, rejects),
        "run": run.astype(np.int64),
    }


def extract_epochs(
    data: np.ndarray,
    cue_samples: np.ndarray,
    gaps: list[tuple[int, int]],
    fs: float,
    tmin: float,
    tmax: float,
) -> np.ndarray:
    """Return (trials, channels, samples) for [cue + tmin, cue + tmax)."""
    offset = int(round(tmin * fs))
    length = int(round((tmax - tmin) * fs))
    epochs = np.empty((len(cue_samples), data.shape[0], length), dtype=np.float32)
    for i, cue in enumerate(cue_samples):
        start, end = int(cue) + offset, int(cue) + offset + length
        if start < 0 or end > data.shape[1]:
            raise ValueError(f"Epoch {i} is outside the recording")
        if any(start < gap_end and end > gap_start for gap_start, gap_end in gaps):
            raise ValueError(f"Epoch {i} overlaps a missing-value gap")
        epochs[i] = data[:, start:end]
    return epochs


def preprocess_file(path: str | Path, config: dict) -> dict:
    """Process one GDF file and return all arrays to be saved. Writes nothing."""
    path = Path(path)
    source_hash = dl._sha256(path)
    raw = dl.load_gdf(path)
    fs = float(raw.info["sfreq"])
    if fs != dl.EXPECTED_FS:
        raise ValueError(f"Sampling rate is {fs}, expected {dl.EXPECTED_FS}")

    ch_names = list(raw.ch_names)
    picks = eeg_channel_indices(ch_names)
    trials = build_trial_table(raw)

    data = raw.get_data()  # volts, all 25 channels
    gaps = find_gaps(data, event_samples(raw, dl.RUN_MARKER_CODE))
    raw.close()

    eeg = data[picks] * 1e6  # microvolts
    del data
    filtered = filter_by_segments(
        eeg, gaps, fs, config["l_freq_hz"], config["h_freq_hz"]
    )
    del eeg
    X = extract_epochs(
        filtered,
        trials["cue_sample"],
        gaps,
        fs,
        config["tmin_after_cue_s"],
        config["tmax_after_cue_s"],
    )

    return {
        "X": X,  # microvolts, float32
        **trials,
        "ch_names": np.array([ch_names[i] for i in picks]),
        "sfreq": np.float64(fs),
        "source_file": np.array(path.name),
        "source_sha256": np.array(source_hash),
        "config_json": np.array(json.dumps(config, sort_keys=True)),
        "mne_version": np.array(mne.__version__),
    }


def manifest_row(result: dict) -> dict:
    X, y = result["X"], result["y"]
    return {
        "source_file": str(result["source_file"]),
        "n_trials": X.shape[0],
        "n_channels": X.shape[1],
        "n_samples": X.shape[2],
        "n_rejected": int(result["rejected"].sum()),
        "n_unlabeled": int((y == -1).sum()),
        "n_runs": len(np.unique(result["run"])),
        "max_abs_uv": round(float(np.abs(X).max()), 2),
        "source_sha256": str(result["source_sha256"]),
        "config_json": str(result["config_json"]),
        "mne_version": str(result["mne_version"]),
    }


def write_manifest(rows: list[dict], path: Path) -> None:
    """Update the manifest: replace rows of processed files, keep the others."""
    merged = {}
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as f:
            merged = {row["source_file"]: row for row in csv.DictReader(f)}
    merged.update({row["source_file"]: row for row in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(merged[name] for name in sorted(merged))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess BCI IV-2a GDF files")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--only", nargs="+", help="file stems, e.g. A01T A01E")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing processed files"
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    files = dl.list_gdf_files(PROJECT_ROOT / config["raw_dir"])
    if args.only:
        unknown = set(args.only) - {p.stem for p in files}
        if unknown:
            raise SystemExit(f"Unknown file(s): {sorted(unknown)}")
        files = [p for p in files if p.stem in args.only]

    out_dir = PROJECT_ROOT / config["output_dir"]
    existing = [p.stem for p in files if (out_dir / f"{p.stem}.npz").exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            f"Output already exists for {existing}. Use --overwrite to replace."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in files:
        result = preprocess_file(path, config)
        np.savez_compressed(out_dir / f"{path.stem}.npz", **result)
        row = manifest_row(result)
        rows.append(row)
        print(
            f"[preprocess] {path.name}: X={result['X'].shape}, "
            f"rejected={row['n_rejected']}, unlabeled={row['n_unlabeled']}, "
            f"max_abs={row['max_abs_uv']} uV"
        )
        write_manifest(rows, PROJECT_ROOT / config["manifest_path"])
    print(f"Done: {len(rows)} file(s) saved to {out_dir}")


if __name__ == "__main__":
    main()
