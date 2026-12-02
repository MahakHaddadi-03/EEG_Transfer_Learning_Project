"""Checks for the true labels. Writes nothing.

Run from the project root:  python -m tests.test_labels
T files: .mat labels must equal the labels read from the GDF files (this tests
the label format and trial order). E files: structure checks only, because
no second source exists for them.
"""

from __future__ import annotations

import sys

import numpy as np

from src import labels

STEMS = [f"A0{s}{x}" for s in range(1, 10) for x in "TE"]


def check(stem: str) -> list[str]:
    failures = []
    session = labels.load_session(stem)  # raises if T labels differ from GDF
    y = session["y"]
    if session["X"].shape != (288, 22, 500):
        failures.append(f"X shape {session['X'].shape}")
    if y.shape != (288,) or np.bincount(y, minlength=4).tolist() != [72] * 4:
        failures.append(f"class counts {np.bincount(y, minlength=4).tolist()}")
    if not (np.bincount(session["run"]) == 48).all():
        failures.append("runs do not have 48 trials")
    return failures


def main() -> None:
    total = 0
    for stem in STEMS:
        try:
            problems = check(stem)
        except Exception as error:
            problems = [f"{type(error).__name__}: {error}"]
        print(f"[{stem}]", "ok" if not problems else problems)
        total += len(problems)
    if total:
        print(f"\n{total} CHECK(S) FAILED")
        sys.exit(1)
    print(f"\nALL CHECKS PASSED ({len(STEMS)} sessions)")


if __name__ == "__main__":
    main()
