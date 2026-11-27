"""Data loading and inspection for BCI Competition IV Dataset 2a GDF files.

Read-only helpers. Raw GDF files under data/raw/BCI_IV_2a are never modified.
One file is loaded at a time to respect the 8 GB RAM constraint.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import mne
import numpy as np


# ---------------------------------------------------------------------------
# Official annotation codes for BCI Competition IV Dataset 2a
# Source: https://www.bbci.de/competition/iv/desc_2a.pdf
# ---------------------------------------------------------------------------
CODE_MEANING: dict[int, str] = {
    276: "eyes open",
    277: "eyes closed",
    768: "trial start",
    769: "left hand",
    770: "right hand",
    771: "foot",
    772: "tongue",
    783: "unknown cue",
    1023: "rejected trial",
    1072: "eye movements",
    32766: "new run",
}

# Cue codes include unknown cue (783) because E files use it in place of class cues.
CUE_CODES: tuple[int, ...] = (769, 770, 771, 772, 783)
# Class codes are only the four motor-imagery classes.
CLASS_CODES: tuple[int, ...] = (769, 770, 771, 772)
REJECT_CODE: int = 1023
TRIAL_START_CODE: int = 768
RUN_MARKER_CODE: int = 32766

EXPECTED_FS: float = 250.0
EXPECTED_CHANNEL_COUNT: int = 25
EXPECTED_TRIALS_PER_SESSION: int = 288
EXPECTED_CUES_PER_CLASS_T: int = 72  # 12 per class x 6 runs


def list_gdf_files(raw_dir: str | Path) -> list[Path]:
    """Return all .gdf files in raw_dir, sorted by name.

    Raises FileNotFoundError if the folder is missing or contains no .gdf files.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data folder not found: {raw_dir}")
    files = sorted(raw_dir.glob("*.gdf"))
    if not files:
        raise FileNotFoundError(f"No .gdf files found in: {raw_dir}")
    return files


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gdf(path: str | Path):
    """Load one GDF file read-only (preload=False) and return an mne.io.Raw."""
    return mne.io.read_raw_gdf(path, preload=False, verbose=False)


def compute_file_summary(raw, path: str | Path) -> dict:
    """Compute the inspection summary for one loaded Raw.

    Pure computation: does not save anything and does not modify raw.
    """
    path = Path(path)
    info = raw.info
    fs = float(info["sfreq"])
    ch_names = list(info.ch_names)
    n_channels = len(ch_names)

    data = raw.get_data()  # (n_channels, n_times) in volts
    n_times = int(data.shape[1])
    duration_s = n_times / fs

    channel_types = dict(zip(ch_names, raw.get_channel_types()))
    eog_channels = [c for c, t in channel_types.items() if t == "eog"]
    eog_typed_as_eeg = [
        c for c in ch_names if "eog" in c.lower() and channel_types.get(c) != "eog"
    ]

    descriptions = [str(d) for d in raw.annotations.description]
    onsets = [float(o) for o in raw.annotations.onset]

    code_counts: dict[str, int] = {}
    for d in descriptions:
        code_counts[d] = code_counts.get(d, 0) + 1

    per_class_cue_counts = {
        str(code): descriptions.count(str(code)) for code in CLASS_CODES
    }
    unknown_cue_count = descriptions.count(str(783))
    cue_count = sum(
        descriptions.count(str(code)) for code in CUE_CODES
    )
    trial_count = descriptions.count(str(TRIAL_START_CODE))
    rejected_count = descriptions.count(str(REJECT_CODE))
    run_marker_count = descriptions.count(str(RUN_MARKER_CODE))

    trial_start_onsets = sorted(
        o for o, d in zip(onsets, descriptions) if d == str(TRIAL_START_CODE)
    )
    cue_onsets = sorted(
        o
        for o, d in zip(onsets, descriptions)
        if d in {str(c) for c in CUE_CODES}
    )

    # Match each cue to the latest trial start at or before it (np.searchsorted).
    # A second cue for the same start counts as unmatched.
    ts = np.array(trial_start_onsets)
    cs = np.array(cue_onsets)

    unmatched_cue_count = 0
    trial_start_has_cue = np.zeros(len(ts), dtype=bool)
    cue_delays: list[float] = []

    if len(cs) > 0:
        cue_target_idx = np.searchsorted(ts, cs, side="right") - 1
        for i, c in enumerate(cs):
            j = int(cue_target_idx[i])
            if j < 0:
                # No trial start at or before this cue.
                unmatched_cue_count += 1
                continue
            if trial_start_has_cue[j]:
                # A second cue for the same start → unmatched.
                unmatched_cue_count += 1
                continue
            trial_start_has_cue[j] = True
            cue_delays.append(float(cs[i] - ts[j]))

    trial_starts_without_cue = int((~trial_start_has_cue).sum())

    if cue_delays:
        cue_delay_min_s = float(min(cue_delays))
        cue_delay_max_s = float(max(cue_delays))
    else:
        cue_delay_min_s = None
        cue_delay_max_s = None

    nan_count = int(np.isnan(data).sum())

    data_uv = data * 1e6
    channel_min_uv: dict[str, float] = {}
    channel_max_uv: dict[str, float] = {}
    channel_samples_at_min: dict[str, int] = {}
    for i, ch in enumerate(ch_names):
        col = data_uv[i]
        min_val = float(np.nanmin(col))
        max_val = float(np.nanmax(col))
        channel_min_uv[ch] = min_val
        channel_max_uv[ch] = max_val
        channel_samples_at_min[ch] = int(np.sum(col == min_val))

    return {
        "file_name": path.name,
        "subject": path.name[1:3],
        "session": path.name[3],
        "fs_hz": fs,
        "n_channels": n_channels,
        "n_times": n_times,
        "duration_s": duration_s,
        "channel_names": ch_names,
        "channel_types": channel_types,
        "eog_channels": eog_channels,
        "eog_typed_as_eeg": eog_typed_as_eeg,
        "annotation_code_counts": code_counts,
        "per_class_cue_counts": per_class_cue_counts,
        "unknown_cue_count": unknown_cue_count,
        "cue_count": cue_count,
        "trial_count": trial_count,
        "rejected_count": rejected_count,
        "run_marker_count": run_marker_count,
        "cue_delay_min_s": cue_delay_min_s,
        "cue_delay_max_s": cue_delay_max_s,
        "unmatched_cue_count": unmatched_cue_count,
        "trial_starts_without_cue": trial_starts_without_cue,
        "nan_count": nan_count,
        "channel_min_uv": channel_min_uv,
        "channel_max_uv": channel_max_uv,
        "channel_samples_at_min": channel_samples_at_min,
    }


def inspect_all(files: list[Path], verbose: bool = True) -> list[dict]:
    """Load one file at a time and compute its summary.

    Returns list of summary dicts. Raw file handles are released between files.
    """
    summaries = []
    for path in files:
        raw = load_gdf(path)
        summary = compute_file_summary(raw, path)
        raw.close()
        del raw
        summaries.append(summary)
        if verbose:
            print(
                f"[inspect] {summary['file_name']}: fs={summary['fs_hz']} Hz, "
                f"ch={summary['n_channels']}, trials={summary['trial_count']}, "
                f"cues={summary['cue_count']}, unknown={summary['unknown_cue_count']}, "
                f"rejected={summary['rejected_count']}, nan={summary['nan_count']}"
            )
    return summaries


def save_summary_csv(summaries: list[dict], out_path: str | Path) -> Path:
    """Save the per-file summaries to data/metadata/bci2a_inventory.csv.

    Computing (inspect_all) and saving are separate steps.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in summaries:
        row = {
            "file_name": s["file_name"],
            "subject": s["subject"],
            "session": s["session"],
            "fs_hz": s["fs_hz"],
            "n_channels": s["n_channels"],
            "n_times": s["n_times"],
            "duration_s": s["duration_s"],
            "channel_names": json.dumps(s["channel_names"]),
            "channel_types": json.dumps(s["channel_types"], sort_keys=True),
            "eog_channels": ";".join(s["eog_channels"]),
            "eog_typed_as_eeg": ";".join(s["eog_typed_as_eeg"]),
            "trial_count": s["trial_count"],
            "cue_count": s["cue_count"],
            "unknown_cue_count": s["unknown_cue_count"],
            "rejected_count": s["rejected_count"],
            "run_marker_count": s["run_marker_count"],
            "unmatched_cue_count": s["unmatched_cue_count"],
            "trial_starts_without_cue": s["trial_starts_without_cue"],
            "cue_delay_min_s": s["cue_delay_min_s"],
            "cue_delay_max_s": s["cue_delay_max_s"],
            "nan_count": s["nan_count"],
            "channel_min_uv": json.dumps(s["channel_min_uv"], sort_keys=True),
            "channel_max_uv": json.dumps(s["channel_max_uv"], sort_keys=True),
            "channel_samples_at_min": json.dumps(
                s["channel_samples_at_min"], sort_keys=True
            ),
        }
        for code in CLASS_CODES:
            row[f"cue_{code}"] = s["per_class_cue_counts"][str(code)]
        row["annotation_code_counts"] = json.dumps(
            s["annotation_code_counts"], sort_keys=True
        )
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[save] wrote {len(rows)} rows to {out_path}")
    return out_path