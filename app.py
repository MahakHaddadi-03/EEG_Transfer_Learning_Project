"""Streamlit dashboard for the EEG transfer-learning agent."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src import agent_graph as ag
from src import cov_uda as cu

ROOT = Path(__file__).resolve().parent
DATASETS = {"BCI IV-2a": "bci2a", "OpenBMI": "openbmi"}
SUBJECT_COUNTS = {"bci2a": 9, "openbmi": 54}
CONSERVATIVE_FAMILIES = ("none", "ea", "ea_near", "ts_ra")
CONSERVATIVE_INPUTS = {
    "bci2a": (ROOT / "outputs/cov_uda_B/selector_outcomes_bci2a_exclude.csv",
              ROOT / "outputs/cov_uda_B/selector_descriptors_bci2a_exclude.npz"),
    "openbmi": (ROOT / "outputs/cov_uda_B/selector_outcomes_openbmi_both.csv",
                ROOT / "outputs/cov_uda_B/selector_descriptors_openbmi_both.npz"),
}
SUMMARY_FILES = {
    "bci2a": ROOT / "outputs/cov_uda_B/cov_uda_summary_bci2a_exclude.json",
    "openbmi": ROOT / "outputs/cov_uda_B/cov_uda_summary_openbmi_both.json",
}


def subject_options(dataset: str) -> list[int]:
    """Return valid numeric subject IDs supported by the current loaders."""
    if dataset not in SUBJECT_COUNTS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return list(range(1, SUBJECT_COUNTS[dataset] + 1))


def conservative_inputs(dataset: str) -> tuple[Path, Path]:
    """Return existing selector outcome and descriptor files for a dataset."""
    if dataset not in CONSERVATIVE_INPUTS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    outcomes, descriptors = CONSERVATIVE_INPUTS[dataset]
    missing = [path for path in (outcomes, descriptors) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing conservative selector input(s): " + ", ".join(map(str, missing)))
    return outcomes, descriptors


def metric_percent(value):
    """Convert a 0..1 metric to percentage units, preserving unavailable values."""
    return None if value is None else 100.0 * float(value)


def selector_families(mode: str) -> tuple[str, ...]:
    """Use exactly the strategies represented by prepared conservative outcomes."""
    if mode == "conservative":
        return CONSERVATIVE_FAMILIES
    if mode == "fixed":
        return tuple(sorted(cu.PREDICTORS))
    raise ValueError(f"Unsupported selector mode: {mode}")


def _metric_text(value) -> str:
    percentage = metric_percent(value)
    return "N/A" if percentage is None else f"{percentage:.2f}%"


def _kappa_text(value) -> str:
    """Cohen's kappa is not a percentage; show it as a plain number."""
    return "N/A" if value is None else f"{float(value):.3f}"


def selection_summary(selection: dict) -> str:
    """One plain-language sentence describing what the selector decided (no labels involved)."""
    strategy = selection.get("strategy")
    if selection.get("policy") == "conservative":
        if selection.get("switched"):
            return (f"Switched from EA to `{strategy}`: the predicted gain exceeded the safety margin "
                    f"({selection.get('margin')}). This decision uses unlabeled data only.")
        return "Stayed with EA: the evidence for another strategy was not strong enough."
    return f"Fixed strategy `{strategy}` (no selection)."


def outcome_note(selection: dict, difference_pp) -> tuple[str, str]:
    """(level, text) comparing the final score with fixed EA. Scoring happens after the decision."""
    if difference_pp is None:
        return "info", "No metrics available."
    if selection.get("policy") == "conservative" and not selection.get("switched"):
        return "info", "The selector kept EA, so the result is identical to the fixed EA baseline."
    if abs(difference_pp) < 1e-9:
        return "info", "Same score as fixed EA."
    if difference_pp > 0:
        return "success", f"Better than fixed EA by {difference_pp:.2f} percentage points on this subject."
    return ("warning", f"Worse than fixed EA by {abs(difference_pp):.2f} percentage points on this subject. "
            "The selector cannot see test labels when it decides, so this can happen.")


def _safe_run_details(run: dict) -> dict:
    """Expose compact run details only; never send raw EEG arrays to the UI."""
    return {key: run.get(key) for key in ("subject", "status", "validation", "features", "selection",
                                           "prediction", "metrics") if key in run}


def main() -> None:
    st.set_page_config(page_title="EEG Transfer Learning Agent", page_icon="🧠", layout="wide")
    st.markdown("""
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #0b1120; color: #e5e7eb; direction: ltr; }
    [data-testid="stSidebar"] { background: #111827; }
    [data-testid="stSidebar"] * { direction: ltr; text-align: left; }
    [data-testid="stMetric"] { background: #151f32; border: 1px solid #26344c;
      padding: 1rem; border-radius: .75rem; }
    div.stButton > button[kind="primary"] { background: #38bdf8; color: #082f49;
      border: 0; font-weight: 700; }
    </style>
    """, unsafe_allow_html=True)

    st.title("EEG Transfer Learning Agent")
    st.caption("Run the LangGraph workflow and compare the selected strategy with the Fixed EA Baseline.")

    with st.sidebar:
        st.header("Experiment Configuration")
        dataset_label = st.selectbox("Dataset", list(DATASETS))
        dataset = DATASETS[dataset_label]
        subject = st.selectbox("Subject", subject_options(dataset), format_func=lambda value: f"{value:02d}")
        mode_label = st.selectbox("Strategy Selection", ["Fixed", "Conservative"])
        mode = {"Fixed": "fixed", "Conservative": "conservative"}[mode_label]
        available = sorted(cu.PREDICTORS)
        if mode == "fixed":
            fixed_strategy = st.selectbox("Fixed Strategy", available, index=available.index("ea"))
        else:
            fixed_strategy = "ea"
            st.caption("Conservative mode: EA is the default. The selector switches only when its predicted "
                       "gain exceeds a margin chosen on the training subjects.")
        score_label = st.radio("Evaluation", ["Evaluation Enabled", "Evaluation Disabled"], index=0)
        score = score_label == "Evaluation Enabled"

        outcomes = descriptors = None
        if mode == "conservative":
            try:
                outcomes, descriptors = conservative_inputs(dataset)
                st.caption("Selector inputs are loaded from existing project files.")
                st.code(f"Outcomes: {outcomes.name}\nDescriptors: {descriptors.name}", language=None)
            except FileNotFoundError as exc:
                st.error(str(exc))

        run_clicked = st.button("Run Comparison", type="primary", use_container_width=True,
                                disabled=(mode == "conservative" and outcomes is None))

    st.subheader("Experiment Overview")
    overview = st.columns(4)
    overview[0].metric("Dataset", dataset_label)
    overview[1].metric("Subject", f"{subject:02d}")
    overview[2].metric("Strategy Selection", mode_label)
    overview[3].metric("Evaluation", score_label)

    if run_clicked:
        try:
            with st.spinner("Running both graph paths with identical scientific inputs…"):
                result = ag.compare_agent_to_fixed_ea(
                    dataset=dataset,
                    subject=subject,
                    mode=mode,
                    fixed_strategy=fixed_strategy,
                    families=selector_families(mode),
                    outcomes_path=outcomes,
                    descriptors_path=descriptors,
                    score=score,
                )
            st.session_state["comparison_result"] = result
            st.session_state["comparison_key"] = (dataset, subject, mode, score, fixed_strategy)
            st.session_state["comparison_error"] = None
        except Exception as exc:
            st.session_state["comparison_error"] = f"{type(exc).__name__}: {exc}"

    if st.session_state.get("comparison_error"):
        st.error(st.session_state["comparison_error"])

    result = st.session_state.get("comparison_result")
    if result:
        current_key = (dataset, subject, mode, score, fixed_strategy)
        if st.session_state.get("comparison_key") != current_key:
            st.info("The displayed result belongs to a previous configuration. Select Run Comparison to run the current settings.")
        st.subheader("Agent Execution")
        status_cols = st.columns(2)
        status_cols[0].metric("Selector Run Status", result["status"]["selected"] or "Unknown")
        status_cols[1].metric("Fixed EA Baseline Status", result["status"]["fixed_ea"] or "Unknown")

        run_selected = result["runs"]["selected"]
        selection = run_selected.get("selection", {})
        st.subheader("Strategy Selection")
        st.write(f"**Selected Strategy:** `{result['selected_strategy']}`")
        st.write(f"**Fixed EA Baseline:** `{result['baseline_strategy']}`")
        if selection:
            st.info(selection_summary(selection))
            with st.expander("Selection details"):
                st.json({key: value for key, value in selection.items() if key != "strategy"})

        if not result["scored"]:
            st.info("Evaluation was intentionally disabled. Target test labels were not loaded, and no metrics are reported.")
        else:
            st.subheader("Performance Comparison")
            metrics = result["metrics"]
            left, right = st.columns(2)
            left.metric("Selected Strategy Balanced Accuracy", _metric_text(metrics["selected"]["balanced_accuracy"]))
            right.metric("Fixed EA Baseline Balanced Accuracy", _metric_text(metrics["fixed_ea"]["balanced_accuracy"]))
            left, right = st.columns(2)
            left.metric("Selected Strategy Cohen's Kappa", _kappa_text(metrics["selected"]["cohen_kappa"]))
            right.metric("Fixed EA Baseline Cohen's Kappa", _kappa_text(metrics["fixed_ea"]["cohen_kappa"]))
            difference = metrics["balanced_accuracy_difference_pp"]
            st.metric("Performance Difference (percentage points)", "N/A" if difference is None else f"{difference:+.2f}")
            st.caption("Difference = selected strategy Balanced Accuracy minus Fixed EA Baseline Balanced Accuracy.")
            level, note = outcome_note(selection, difference)
            getattr(st, level)(note)
            st.table([
                {"Run": "Selected Strategy", "Strategy": result["selected_strategy"],
                 "Balanced Accuracy": _metric_text(metrics["selected"]["balanced_accuracy"]),
                 "Cohen's Kappa": _kappa_text(metrics["selected"]["cohen_kappa"])},
                {"Run": "Fixed EA Baseline", "Strategy": result["baseline_strategy"],
                 "Balanced Accuracy": _metric_text(metrics["fixed_ea"]["balanced_accuracy"]),
                 "Cohen's Kappa": _kappa_text(metrics["fixed_ea"]["cohen_kappa"])},
            ])

        st.subheader("Graph Execution Logs")
        log_left, log_right = st.columns(2)
        with log_left:
            st.markdown("**Selected Strategy Run**")
            st.json(result["decision_logs"]["selected"])
        with log_right:
            st.markdown("**Fixed EA Baseline Run**")
            st.json(result["decision_logs"]["fixed_ea"])

        with st.expander("Run Diagnostics"):
            st.json({"selected": _safe_run_details(result["runs"]["selected"]),
                     "fixed_ea": _safe_run_details(result["runs"]["fixed_ea"])})

    st.subheader("Previously Computed Experiment Results")
    summary_path = SUMMARY_FILES[dataset]
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            st.caption(f"Previously computed summary, separate from the current run: `{summary_path.relative_to(ROOT)}`")
            st.json({"dataset": summary.get("dataset"), "tag": summary.get("tag"),
                     "n_subjects": summary.get("n_subjects"),
                     "best_fixed_strategy": summary.get("best_fixed_strategy"),
                     "strategies": summary.get("strategies", {})})
        except (OSError, json.JSONDecodeError) as exc:
            st.warning(f"Could not read the saved summary: {exc}")
    else:
        st.info("No saved experiment summary was found at the expected path for this dataset.")


if __name__ == "__main__":
    main()
