"""Stage 4: compare the four prespecified CSP + LDA configurations.

Reads the four fold-result CSV files written by
`python -m src.csp_lda_baseline` and writes a descriptive comparison.
It does NOT choose a configuration: the primary analysis stays
rejected_policy=exclude, reg=None (decided before any result).

Run from the project root (use the same folder you passed to
`src.csp_lda_baseline --output-dir`; the default is outputs/stage4_csp_lda):
    python -m src.sensitivity_summary [--output-dir PATH]

All p-values are exploratory: 9 subjects, overlapping LOSO training sets and
no multiple-comparison correction. Include vs exclude also changes the test set.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binom, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage4_csp_lda"
PRIMARY = ("exclude", "none")
CONFIGS = [PRIMARY, ("exclude", "oas"), ("include", "none"), ("include", "oas")]
METRICS = ("accuracy", "balanced_accuracy", "cohen_kappa")


def load_config(output_dir: Path, policy: str, reg: str) -> list[dict]:
    path = output_dir / f"fold_results_rejected-{policy}_reg-{reg}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. Run src.csp_lda_baseline first.")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 9:
        raise ValueError(f"{path.name}: expected 9 folds, found {len(rows)}")
    return rows


def chance_threshold(n_trials: int, alpha: float = 0.05) -> int:
    """Smallest number of correct trials that beats chance (one-sided binomial)."""
    return int(binom.isf(alpha, n_trials, 0.5)) + 1


def paired_difference(primary: list[float], other: list[float]) -> dict:
    diff = np.asarray(other) - np.asarray(primary)
    try:
        p_value = float(wilcoxon(diff).pvalue)
    except ValueError:  # all differences are zero
        p_value = float("nan")
    return {
        "mean_diff": float(diff.mean()),
        "sd_diff": float(diff.std(ddof=1)),
        "n_better": int((diff > 0).sum()),
        "n_worse": int((diff < 0).sum()),
        "n_equal": int((diff == 0).sum()),
        "wilcoxon_p": p_value,
    }


def build_summary(output_dir: Path = OUTPUT_DIR) -> tuple[list[dict], list[dict]]:
    results = {cfg: load_config(output_dir, *cfg) for cfg in CONFIGS}
    subjects = [r["target_subject"] for r in results[PRIMARY]]
    for cfg, rows in results.items():
        if [r["target_subject"] for r in rows] != subjects:
            raise ValueError(f"Subjects of {cfg} differ from the primary run")

    per_subject = []
    for i, subject in enumerate(subjects):
        row = {"subject": subject}
        for (policy, reg), rows in results.items():
            row[f"acc_{policy}_{reg}"] = float(rows[i]["accuracy"])
            row[f"n_test_{policy}_{reg}"] = int(rows[i]["n_test_trials"])
        n = int(results[PRIMARY][i]["n_test_trials"])
        correct = round(float(results[PRIMARY][i]["accuracy"]) * n)
        needed = chance_threshold(n)
        row["primary_chance_threshold_acc"] = needed / n
        row["primary_above_chance"] = correct >= needed
        per_subject.append(row)

    # (label, reference, other): difference = other - reference
    pairs = [
        ("oas effect | exclude", ("exclude", "none"), ("exclude", "oas")),
        ("oas effect | include", ("include", "none"), ("include", "oas")),
        ("include effect | reg none", ("exclude", "none"), ("include", "none")),
        ("include effect | reg oas", ("exclude", "oas"), ("include", "oas")),
        ("combined vs primary", ("exclude", "none"), ("include", "oas")),
    ]
    comparisons = []
    for label, ref, other in pairs:
        for metric in METRICS:
            stats = paired_difference(
                [float(r[metric]) for r in results[ref]],
                [float(r[metric]) for r in results[other]],
            )
            comparisons.append({"comparison": label, "metric": metric, **stats})
    return per_subject, comparisons


def write_outputs(per_subject, comparisons, output_dir: Path = OUTPUT_DIR) -> None:
    for name, rows in (("sensitivity_per_subject", per_subject),
                       ("sensitivity_comparisons", comparisons)):
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    per_subject, comparisons = build_summary(args.output_dir)
    write_outputs(per_subject, comparisons, args.output_dir)
    print("Accuracy per subject (policy/reg) and primary chance check")
    for r in per_subject:
        print(
            f"{r['subject']}  exclude/none={r['acc_exclude_none']:.3f}  "
            f"exclude/oas={r['acc_exclude_oas']:.3f}  "
            f"include/none={r['acc_include_none']:.3f}  "
            f"include/oas={r['acc_include_oas']:.3f}  "
            f"n_test={r['n_test_exclude_none']}/{r['n_test_include_none']}  "
            f"chance>{r['primary_chance_threshold_acc']:.3f} "
            f"above={r['primary_above_chance']}"
        )
    print("\nPaired differences (other - reference), exploratory only")
    for c in comparisons:
        print(
            f"{c['comparison']:<26} {c['metric']:<18} mean={c['mean_diff']:+.4f} "
            f"sd={c['sd_diff']:.4f} better/worse/equal="
            f"{c['n_better']}/{c['n_worse']}/{c['n_equal']} p={c['wilcoxon_p']:.3f}"
        )
    print("\nDescriptive only: the primary configuration is not changed by these results.")


if __name__ == "__main__":
    main()
