"""True class labels for BCI IV-2a and access to processed sessions.

The label files (true_labels.zip from the competition site) hold one
"classlabel" array per session: 288 values, 1=left hand, 2=right hand,
3=foot, 4=tongue (same order as cue codes 769-772). They are converted to
0-3 to match the "y" array in the processed files.

Rule: labels of a target subject are only for final scoring (see AGENTS.md).
Functions here only load data; they do not decide who may use what.

Run from the project root:  python -m src.labels   (prints a short summary)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = PROJECT_ROOT / "data" / "raw" / "BCI_IV_2a_labels"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "bci2a"
N_TRIALS = 288
CLASS_NAMES = ("left", "right", "foot", "tongue")


def load_true_labels(stem: str, label_dir: Path = LABEL_DIR) -> np.ndarray:
    """Return the 288 true labels (0-3) of one session, e.g. stem="A01E"."""
    path = Path(label_dir) / f"{stem}.mat"
    if not path.is_file():
        raise FileNotFoundError(f"Label file not found: {path}")
    raw = sio.loadmat(path)["classlabel"].ravel().astype(np.int64)
    if raw.shape != (N_TRIALS,) or not np.isin(raw, [1, 2, 3, 4]).all():
        raise ValueError(f"{path.name}: unexpected labels (shape {raw.shape})")
    return raw - 1


def load_session(
    stem: str,
    processed_dir: Path = PROCESSED_DIR,
    label_dir: Path = LABEL_DIR,
) -> dict:
    """Load one processed session with true labels in "y".

    Returns X (288, 22, 500), y (0-3), rejected, run, ch_names, sfreq.
    For T files the labels from the .mat file must equal the ones read from
    the GDF file; otherwise an error is raised. For E files the .mat file is
    the only source (the GDF file has no class labels).
    """
    with np.load(Path(processed_dir) / f"{stem}.npz") as saved:
        session = {k: saved[k] for k in ("X", "rejected", "run", "ch_names", "sfreq")}
        y_gdf = saved["y"]
    y_true = load_true_labels(stem, label_dir)
    if stem.endswith("T"):
        if not np.array_equal(y_gdf, y_true):
            raise ValueError(f"{stem}: .mat labels differ from GDF labels")
    elif not (y_gdf == -1).all():
        raise ValueError(f"{stem}: E file unexpectedly has labels in the GDF file")
    session["y"] = y_true
    return session


if __name__ == "__main__":
    for s in range(1, 10):
        for x in "TE":
            y = load_session(f"A0{s}{x}")["y"]
            print(f"A0{s}{x}", np.bincount(y, minlength=4).tolist())
