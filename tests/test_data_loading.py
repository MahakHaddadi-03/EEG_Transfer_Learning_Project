"""Stage 2 checks for src/data_loading.py (plain Python, no pytest).

Run from the project root inside the eeg-project environment:
    python -m tests.test_data_loading

Reads the real GDF files, loads each one once and writes nothing.
Expected values come from https://www.bbci.de/competition/iv/desc_2a.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

from src import data_loading as dl

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "BCI_IV_2a"
EXPECTED_FILES = sorted(f"A{i:02d}{s}.gdf" for i in range(1, 10) for s in "TE")
CUE_DELAY_S = 2.0
CUE_DELAY_TOLERANCE_S = 0.05


def check_summary(s: dict) -> list[str]:
    """Return a list of failure messages for one file summary (empty = passed)."""
    failures: list[str] = []

    def check(label: str, actual, expected) -> None:
        if actual != expected:
            failures.append(
                f"{s['file_name']}: {label} = {actual}, expected {expected}"
            )

    n = dl.EXPECTED_TRIALS_PER_SESSION
    check("sampling frequency", s["fs_hz"], dl.EXPECTED_FS)
    check("channel count", s["n_channels"], dl.EXPECTED_CHANNEL_COUNT)
    check("trial count", s["trial_count"], n)
    check("cue count", s["cue_count"], n)
    check("unmatched cues", s["unmatched_cue_count"], 0)
    check("trial starts without cue", s["trial_starts_without_cue"], 0)

    # A missing delay is a failure, not something to skip.
    for key in ("cue_delay_min_s", "cue_delay_max_s"):
        value = s[key]
        if value is None or abs(value - CUE_DELAY_S) > CUE_DELAY_TOLERANCE_S:
            failures.append(f"{s['file_name']}: {key} = {value}, expected about 2 s")

    is_train = s["session"] == "T"
    check("unknown cues (783)", s["unknown_cue_count"], 0 if is_train else n)
    for code in dl.CLASS_CODES:
        expected = dl.EXPECTED_CUES_PER_CLASS_T if is_train else 0
        check(f"cues with code {code}", s["per_class_cue_counts"][str(code)], expected)

    return failures


def main() -> int:
    files = dl.list_gdf_files(RAW_DIR)
    failures: list[str] = []

    names = [f.name for f in files]
    if names != EXPECTED_FILES:
        failures.append(f"file list = {names}, expected {EXPECTED_FILES}")

    hashes_before = {f: dl._sha256(f) for f in files}

    for path in files:
        try:
            summary = dl.inspect_all([path])[0]
        except Exception as error:  # report it and continue with the other files
            failures.append(f"{path.name}: {type(error).__name__}: {error}")
            continue
        failures.extend(check_summary(summary))

    for path, old_hash in hashes_before.items():
        if dl._sha256(path) != old_hash:
            failures.append(f"{path.name}: raw file changed during inspection")

    if failures:
        print(f"\n{len(failures)} CHECK(S) FAILED:")
        for message in failures:
            print(" -", message)
        return 1

    print(f"\nALL CHECKS PASSED ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
