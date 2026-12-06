"""Preprocessing of OpenBMI (Lee et al. 2019) motor-imagery files, one subject-session at a time.

Input : sess{NN}_subj{NN}_EEG_MI.mat with the structs EEG_MI_train and EEG_MI_test
        (62 EEG channels, 1000 Hz, 100 trials each, left/right hand).
Output: one .npz per subject-session with X (200, 62, 500) in the SAME layout as
        the BCI IV-2a files (y: 0 = left, 1 = right), so adaptation code is reused.

Steps (settings in configs/preprocessing_openbmi.json, fixed in advance):
1. band-pass 8-30 Hz, zero-phase FIR, applied to each phase recording at 1000 Hz,
2. cut [cue + 0.5 s, cue + 2.5 s) from the filtered signal,
3. keep every 4th sample (1000 -> 250 Hz; safe because the signal is already <= 30 Hz).

Assumptions that cannot be verified from the file alone (recorded in the npz):
- t is the MATLAB (1-based) sample index of the cue, so Python index = t - 1.
  At 1000 Hz the worst error from this assumption is 1 ms.
- Units of x are assumed to be microvolts (max |x| is stored in the manifest).
- No artifact rejection is applied; the file has no rejected-trial flags
  (the "rejected" array is all False).
Nothing is shared between files; raw files are only read.

Run from the project root:
    python -m src.openbmi_preprocessing --subjects 1
    python -m src.openbmi_preprocessing --subjects 1 --raw-dir E:/openbmi_test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocessing_openbmi.json"
N_EEG_CHANNELS = 62
EXPECTED_FS = 1000.0
PHASES = ("EEG_MI_train", "EEG_MI_test")
CLASS_BY_NAME = {"left": 0, "right": 1}  # same convention as BCI IV-2a
EDGE_MARGIN_S = 2.0  # epochs must stay this far from the ends (filter edge effects)


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if not 0 < config["l_freq_hz"] < config["h_freq_hz"]:
        raise ValueError("Config needs 0 < l_freq_hz < h_freq_hz")
    if not config["tmin_after_cue_s"] < config["tmax_after_cue_s"]:
        raise ValueError("Config needs tmin_after_cue_s < tmax_after_cue_s")
    if config["h_freq_hz"] >= config["target_fs_hz"] / 2:
        raise ValueError("h_freq_hz must be below the new Nyquist frequency")
    return config


def find_file(raw_dir: str | Path, subject: int, session: int) -> Path:
    """Official layout session{N}/s{S}/... first, then a flat folder."""
    raw_dir = Path(raw_dir)
    name = f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
    for candidate in (
        raw_dir / f"session{session}" / f"s{subject:02d}" / name,
        raw_dir / f"session{session}" / f"s{subject}" / name,
        raw_dir / name,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{name} not found under {raw_dir}")


def labels_from_struct(y_dec: np.ndarray, y_class: np.ndarray) -> tuple[np.ndarray, dict]:
    """Labels 0 = left, 1 = right from the class NAMES; y_dec must agree with them.

    Fails if a name is not left/right or if one y_dec value maps to two names.
    Returns (labels, mapping y_dec value -> name).
    """
    y_dec = np.asarray(y_dec).ravel().astype(int)
    names = [str(v).strip().lower() for v in np.atleast_1d(y_class).ravel()]
    if len(names) != y_dec.size:
        raise ValueError(f"{len(names)} class names for {y_dec.size} trials")
    if not set(names) <= set(CLASS_BY_NAME):
        raise ValueError(f"Unexpected class names: {sorted(set(names) - set(CLASS_BY_NAME))}")
    mapping: dict[int, str] = {}
    for code, name in zip(y_dec.tolist(), names):
        if mapping.setdefault(code, name) != name:
            raise ValueError(f"y_dec={code} maps to more than one class name")
    labels = np.array([CLASS_BY_NAME[n] for n in names], dtype=np.int64)
    return labels, {int(k): v for k, v in mapping.items()}


def bandpass(x: np.ndarray, fs: float, l_freq: float, h_freq: float, chunk: int = 16) -> np.ndarray:
    """Zero-phase FIR band-pass of x (n_samples, n_channels). Returns (n_channels, n_samples) float32.

    Channels are filtered in chunks to keep memory low (8 GB RAM).
    """
    n_samples, n_channels = x.shape
    out = np.empty((n_channels, n_samples), dtype=np.float32)
    for a in range(0, n_channels, chunk):
        part = np.ascontiguousarray(x[:, a : a + chunk].T, dtype=np.float64)
        out[a : a + chunk] = mne.filter.filter_data(
            part, sfreq=fs, l_freq=l_freq, h_freq=h_freq,
            method="fir", phase="zero", fir_design="firwin", verbose="error",
        ).astype(np.float32)
    return out


def extract_epochs(
    filtered: np.ndarray, cue_index: np.ndarray, fs: float, tmin: float, tmax: float, target_fs: float
) -> np.ndarray:
    """(trials, channels, samples) from [cue + tmin, cue + tmax), keeping every decim-th sample."""
    if fs % target_fs != 0:
        raise ValueError("fs must be a multiple of target_fs")
    decim = int(round(fs / target_fs))
    offset = int(round(tmin * fs))
    length = int(round((tmax - tmin) * fs))
    if length % decim != 0:
        raise ValueError("epoch length must be a multiple of the decimation factor")
    margin = int(EDGE_MARGIN_S * fs)
    n_samples = filtered.shape[1]
    epochs = np.empty((len(cue_index), filtered.shape[0], length // decim), dtype=np.float32)
    for i, cue in enumerate(np.asarray(cue_index, dtype=np.int64)):
        start, end = int(cue) + offset, int(cue) + offset + length
        if start < margin or end > n_samples - margin:
            raise ValueError(f"Epoch {i} is closer than {EDGE_MARGIN_S} s to the recording edge")
        epochs[i] = filtered[:, start:end:decim]
    return epochs


def _json_field(struct, field: str) -> str:
    """Store optional metadata fields as JSON text, or 'unavailable'."""
    try:
        return json.dumps(np.asarray(getattr(struct, field)).tolist(), default=str)
    except Exception:  # noqa: BLE001 - metadata only, never blocks processing
        return "unavailable"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess_session(path: str | Path, config: dict, *, expected_channels: int = N_EEG_CHANNELS) -> dict:
    """Process one subject-session file and return the arrays to save. Writes nothing."""
    path = Path(path)
    match = re.fullmatch(r"sess(\d\d)_subj(\d\d)_EEG_MI\.mat", path.name)
    if not match:
        raise ValueError(f"Unexpected file name: {path.name}")
    source_hash = _sha256(path)
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)

    X_parts, y_parts, phase_parts, cue_parts, trial_parts = [], [], [], [], []
    mappings, metadata, channel_lists = {}, {}, []
    for phase_id, phase in enumerate(PHASES):
        s = mat[phase]
        x = np.asarray(s.x)
        fs = float(np.asarray(s.fs).ravel()[0])
        chan = [str(c) for c in np.atleast_1d(s.chan)]
        if fs != EXPECTED_FS:
            raise ValueError(f"{phase}: sampling rate is {fs}, expected {EXPECTED_FS}")
        if x.ndim != 2 or x.shape[1] != expected_channels or len(chan) != expected_channels:
            raise ValueError(f"{phase}: expected {expected_channels} channels, x is {x.shape}")
        if len(set(chan)) != len(chan) or not np.isfinite(x).all():
            raise ValueError(f"{phase}: duplicate channel names or non-finite values")
        t = np.asarray(s.t).astype(np.int64).ravel()
        y, mappings[phase] = labels_from_struct(s.y_dec, s.y_class)
        if t.size != y.size:
            raise ValueError(f"{phase}: {t.size} onsets for {y.size} labels")
        if not np.all(np.diff(t) > 0) or t.min() < 1 or t.max() > x.shape[0]:
            raise ValueError(f"{phase}: cue onsets are not increasing or lie outside the recording")

        filtered = bandpass(x, fs, config["l_freq_hz"], config["h_freq_hz"], config.get("filter_chunk_channels", 16))
        max_abs_raw = float(np.abs(x).max())
        del x
        cue_index = t - 1  # MATLAB 1-based -> Python 0-based
        X_parts.append(extract_epochs(
            filtered, cue_index, fs, config["tmin_after_cue_s"], config["tmax_after_cue_s"], config["target_fs_hz"]))
        del filtered
        y_parts.append(y)
        phase_parts.append(np.full(y.size, phase_id, dtype=np.int64))
        cue_parts.append(cue_index)
        trial_parts.append(np.arange(y.size, dtype=np.int64))
        channel_lists.append(chan)
        metadata[phase] = {"ival": _json_field(s, "ival"), "time_interval": _json_field(s, "time_interval"),
                           "max_abs_raw": max_abs_raw}
    if channel_lists[0] != channel_lists[1]:
        raise ValueError("Channel names differ between the train and test phase")
    del mat

    X = np.concatenate(X_parts)
    return {
        "X": X,  # float32, assumed microvolts
        "y": np.concatenate(y_parts),  # 0 = left, 1 = right
        "phase": np.concatenate(phase_parts),  # 0 = train (no feedback), 1 = test (online feedback)
        "trial_in_phase": np.concatenate(trial_parts),
        "cue_sample_1000hz": np.concatenate(cue_parts),
        "rejected": np.zeros(len(X), dtype=bool),  # no rejection flags in this dataset
        "ch_names": np.array(channel_lists[0]),
        "sfreq": np.float64(config["target_fs_hz"]),
        "subject": np.int64(int(match.group(2))),
        "session": np.int64(int(match.group(1))),
        "source_file": np.array(path.name),
        "source_sha256": np.array(source_hash),
        "config_json": np.array(json.dumps(config, sort_keys=True)),
        "mne_version": np.array(mne.__version__),
        "label_mapping_json": np.array(json.dumps(mappings, sort_keys=True)),
        "metadata_json": np.array(json.dumps(metadata, sort_keys=True)),
    }


def manifest_row(result: dict) -> dict:
    X, y, phase = result["X"], result["y"], result["phase"]
    return {
        "source_file": str(result["source_file"]),
        "subject": int(result["subject"]),
        "session": int(result["session"]),
        "n_trials": X.shape[0],
        "n_channels": X.shape[1],
        "n_samples": X.shape[2],
        "n_left_train": int(((y == 0) & (phase == 0)).sum()),
        "n_right_train": int(((y == 1) & (phase == 0)).sum()),
        "n_left_test": int(((y == 0) & (phase == 1)).sum()),
        "n_right_test": int(((y == 1) & (phase == 1)).sum()),
        "max_abs_epoch": round(float(np.abs(X).max()), 2),
        "label_mapping": str(result["label_mapping_json"]),
        "source_sha256": str(result["source_sha256"]),
        "config_json": str(result["config_json"]),
        "mne_version": str(result["mne_version"]),
    }


def write_manifest(rows: list[dict], path: Path) -> None:
    """Replace rows of processed files, keep the others."""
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
    parser = argparse.ArgumentParser(description="Preprocess OpenBMI MI files")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--subjects", nargs="+", type=int, required=True)
    parser.add_argument("--sessions", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--raw-dir", default=None, help="overrides raw_dir of the config")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    raw_dir = Path(args.raw_dir) if args.raw_dir else PROJECT_ROOT / config["raw_dir"]
    out_dir = PROJECT_ROOT / config["output_dir"]
    jobs = [(s, k) for s in args.subjects for k in args.sessions]
    existing = [f"S{s:02d}_sess{k}" for s, k in jobs if (out_dir / f"S{s:02d}_sess{k}.npz").exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Output already exists for {existing}. Use --overwrite to replace.")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for subject, session in jobs:
        result = preprocess_session(find_file(raw_dir, subject, session), config)
        np.savez_compressed(out_dir / f"S{subject:02d}_sess{session}.npz", **result)
        row = manifest_row(result)
        rows.append(row)
        print(f"[openbmi] S{subject:02d} sess{session}: X={result['X'].shape}, "
              f"left/right train={row['n_left_train']}/{row['n_right_train']}, "
              f"test={row['n_left_test']}/{row['n_right_test']}, max_abs={row['max_abs_epoch']}, "
              f"mapping={row['label_mapping']}")
        write_manifest(rows, PROJECT_ROOT / config["manifest_path"])
    print(f"Done: {len(rows)} file(s) saved to {out_dir}")


if __name__ == "__main__":
    main()
