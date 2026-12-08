"""LangGraph orchestration for per-subject transfer-strategy selection.

Role of the graph: coordinate and AUDIT. Every scientific decision (validation
thresholds, strategy choice, classification) is made by implemented algorithms;
no language model is involved and none can invent a number.

Graph (per target subject):

    validate_input -> extract_features -> select_strategy -> execute_<strategy>
                                                                   |
                                                         evaluate -> report
    (an invalid input skips straight to report with status "aborted")

Leakage rules kept by construction:
  * the Target object has no label field; the state never holds target labels;
  * labels are requested only inside the `evaluate` node, after the prediction
    exists, from a separate provider that only that node can call;
  * the selector is trained on outcomes that exclude the held-out subject
    (nested tables from `selector_eval prepare`).

Selection modes:
  fixed        always the same strategy (default: ea) - the baseline decision
  conservative default ea, switch only if the predicted gain beats a margin
               chosen on training subjects (see selector_eval.conservative_pick)

Run from the project root (needs outputs from `selector_eval prepare`):
    python -m src.agent_graph --dataset openbmi --subject 7 --mode conservative \
        --outcomes outputs/cov_uda_B/selector_outcomes_openbmi_both.csv \
        --descriptors outputs/cov_uda_B/selector_descriptors_openbmi_both.npz \
        --families none ea ea_near ts_ra
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import operator
from pathlib import Path
from typing import Annotated, Callable, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

from src import cov_uda as cu
from src import selector_eval as se

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_TRIALS = 20
MAX_LOG_COND_WARN = 12.0  # log condition number above this is only reported, not blocked


class AgentState(TypedDict, total=False):
    dataset: str
    subject: str
    status: str                       # running | ok | aborted
    validation: dict
    features: dict
    selection: dict
    prediction: dict                  # summary only (counts), never labels
    metrics: dict
    decision_log: Annotated[list, operator.add]


# --------------------------------------------------------------------------
# Selection policies (pure functions of label-free features)
# --------------------------------------------------------------------------
Selector = Callable[[np.ndarray], tuple[str, dict]]


def fixed_selector(strategy: str = "ea") -> Selector:
    def select(_x):
        return strategy, {"policy": "fixed", "default": strategy}
    return select


def conservative_from_tables(rows, descriptors: dict, families, held_out: int) -> Selector:
    """Train the conservative selector for held-out subject `held_out` from nested outcome
    tables (training outcomes already exclude the held-out subject)."""
    families = tuple(families)
    if not rows:
        raise ValueError("selector outcome table is empty")
    if held_out not in descriptors:
        raise ValueError(f"missing unlabeled descriptor for held-out subject {held_out}")
    required = {"held_out", "subject", "strategy", "ba"}
    for row in rows:
        missing_fields = required - set(row)
        if missing_fields:
            raise ValueError(f"outcome rows are missing required fields: {sorted(missing_fields)}")
        if row["strategy"] not in families:
            continue
        if not np.isfinite(float(row["ba"])):
            raise ValueError("outcome table contains non-finite strategy outcomes")
    seen = set()
    for row in rows:
        key = (int(row["held_out"]), int(row["subject"]), row["strategy"])
        if key in seen:
            raise ValueError(f"duplicate outcome row for held-out/subject/strategy {key}")
        seen.add(key)
    for held_fold in sorted({int(row["held_out"]) for row in rows}):
        for subject in sorted({int(row["subject"]) for row in rows if int(row["held_out"]) == held_fold}):
            present = {row["strategy"] for row in rows
                       if int(row["held_out"]) == held_fold and int(row["subject"]) == subject}
            if present != set(families):
                raise ValueError(f"subject {subject} in fold {held_fold} lacks one or more requested strategy outcomes")
    table_all = se._table(rows, families)
    if held_out not in table_all:
        raise ValueError(f"outcome table has no nested fold for held-out subject {held_out}")
    table = table_all[held_out]
    if not table:
        raise ValueError(f"outcome table has no subjects in held-out fold {held_out}")
    # Completeness was checked on the raw rows before _table() converted each
    # subject's outcomes into a numeric vector.
    train = sorted(j for j in table if j != held_out)
    subjects = sorted(descriptors)
    if any(j not in descriptors for j in train):
        raise ValueError("outcome table contains training subjects without descriptors")
    if len(train) < 2:
        raise ValueError("at least two training subjects are required for conservative selection")

    def logs(excl):
        return [descriptors[s][1] for s in subjects if s not in excl]

    X = np.array([se.feature_vector(*descriptors[j], logs({held_out, j})) for j in train])
    Y = np.array([table[j] for j in train])
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    Xz = (X - mu) / sd
    ref = families.index("ea") if "ea" in families else 0

    def select(x):
        xz = ((np.asarray(x, dtype=float) - mu) / sd).reshape(1, -1)
        pick, margin = se.conservative_pick(Xz, Y, xz, ref)
        return families[pick], {"policy": "conservative", "default": families[ref], "margin": margin,
                                "n_training_subjects": len(train),
                                "switched": bool(pick != ref)}
    return select


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------
def build_graph(sources: dict, target: cu.Target, selector: Selector, families,
                label_provider: Callable[[], np.ndarray] | None = None,
                dataset: str = "unspecified", protocol: str = "provided data objects"):
    """Compile the graph for one target subject.

    sources: labeled source subjects (the held-out subject must NOT be included).
    label_provider: called only in the evaluate node (final scoring); None = no scoring.
    """
    families = tuple(families)
    if not sources:
        raise ValueError("at least one labeled source subject is required")
    if not families or len(set(families)) != len(families):
        raise ValueError("families must be a non-empty sequence without duplicates")
    unknown = [name for name in families if name not in cu.PREDICTORS]
    if unknown:
        raise ValueError(f"unknown strategy families: {unknown}")
    if dataset not in {"bci2a", "openbmi", "unspecified"}:
        raise ValueError(f"unsupported dataset {dataset!r}")
    src_list = [sources[s] for s in sorted(sources)]

    def validate_input(_state):
        covs = np.asarray(target.cov_adapt)
        problems, warnings = [], []
        if covs.ndim != 3 or covs.shape[1] != covs.shape[2]:
            problems.append(f"covariances must be (n, C, C), got {covs.shape}")
        else:
            if covs.shape[0] < MIN_TRIALS:
                problems.append(f"only {covs.shape[0]} unlabeled adaptation trials (< {MIN_TRIALS})")
            if not np.all(np.isfinite(covs)):
                problems.append("non-finite values in adaptation covariances")
            ch = {s.cov_adapt.shape[1] for s in src_list}
            if ch != {covs.shape[1]}:
                problems.append(f"channel count {covs.shape[1]} differs from sources {sorted(ch)}")
        if not problems:
            eig = np.linalg.eigvalsh(covs.mean(axis=0))
            if eig.min() <= 0:
                problems.append("mean covariance is not positive definite")
            else:
                lc = float(np.log(eig.max() / eig.min()))
                if lc > MAX_LOG_COND_WARN:
                    warnings.append(f"ill-conditioned mean covariance (log cond {lc:.1f})")
        ok = not problems
        info = {"ok": ok, "problems": problems, "warnings": warnings,
                "dataset": dataset, "protocol": protocol,
                "n_adapt_trials": int(covs.shape[0]) if covs.ndim == 3 else 0, "n_sources": len(src_list)}
        if target.name in {s.name for s in src_list}:
            problems.append("target subject is also present among source subjects")
            ok = False
            info["ok"] = False
            info["problems"] = problems
        return {"validation": info, "status": "running" if ok else "aborted",
                "decision_log": [{"node": "validate_input", **info}]}

    def extract_features(_state):
        feats, log_ref = se.subject_descriptor(target.cov_adapt)
        src_logs = [se.subject_descriptor(s.cov_adapt)[1] for s in src_list]
        vec = se.feature_vector(feats, log_ref, src_logs)
        named = dict(zip(se.FEATURES, (float(v) for v in vec)))
        return {"features": named, "decision_log": [{"node": "extract_features", "features": named}]}

    def select_strategy(state):
        vec = np.array([state["features"][k] for k in se.FEATURES])
        # This call boundary receives only target-derived unlabeled features.
        # Target test labels are held exclusively by evaluate()'s provider.
        strategy, info = selector(vec.copy())
        if strategy not in families or strategy not in cu.PREDICTORS:
            raise ValueError(f"selector returned unknown strategy {strategy!r}")
        sel = {"strategy": strategy, **info}
        return {"selection": sel, "decision_log": [{"node": "select_strategy", **sel}]}

    def make_executor(name):
        def execute(_state):
            y_pred, diag = cu.PREDICTORS[name](src_list, target)
            y_pred = np.asarray(y_pred)
            summary = {"strategy": name, "n_test_trials": int(len(y_pred)),
                       "predicted_right_fraction": float(np.mean(y_pred == 1)),
                       "prediction_digest": hashlib.sha256(np.ascontiguousarray(y_pred).tobytes()).hexdigest()}
            # predictions are kept outside the serialisable state summary on purpose
            execute.last = y_pred
            return {"prediction": summary, "decision_log": [{"node": f"execute_{name}", **summary}]}
        execute.last = None
        return execute

    executors = {f: make_executor(f) for f in families}

    def evaluate(state):
        name = state["selection"]["strategy"]
        if label_provider is None:
            return {"metrics": {}, "status": "ok",
                    "decision_log": [{"node": "evaluate", "note": "no labels supplied, nothing scored"}]}
        supplied = label_provider()
        if isinstance(supplied, dict):
            y_true = np.asarray(supplied["y"])
            evaluation_mask = np.asarray(supplied.get("binary_mask", np.ones(len(y_true), dtype=bool)), dtype=bool)
        else:
            y_true = np.asarray(supplied)
            evaluation_mask = np.ones(len(y_true), dtype=bool)
        y_pred = executors[name].last
        if y_pred is None or len(y_true) != len(y_pred):
            raise ValueError("final evaluation labels and predictions have different lengths")
        if evaluation_mask.shape != y_true.shape or not evaluation_mask.any():
            raise ValueError("final evaluation mask is invalid or selects no trials")
        y_true, y_pred = y_true[evaluation_mask], y_pred[evaluation_mask]
        m = {"balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
             "kappa": float(cohen_kappa_score(y_true, y_pred))}
        return {"metrics": m, "status": "ok", "decision_log": [{"node": "evaluate", **m}]}

    def report(state):
        return {"decision_log": [{"node": "report", "status": state.get("status"),
                                  "strategy": state.get("selection", {}).get("strategy")}]}

    g = StateGraph(AgentState)
    g.add_node("validate_input", validate_input)
    g.add_node("extract_features", extract_features)
    g.add_node("select_strategy", select_strategy)
    for f in families:
        g.add_node(f"execute_{f}", executors[f])
    g.add_node("evaluate", evaluate)
    g.add_node("report", report)
    g.add_edge(START, "validate_input")
    g.add_conditional_edges("validate_input",
                            lambda s: "extract_features" if s["validation"]["ok"] else "report",
                            {"extract_features": "extract_features", "report": "report"})
    g.add_edge("extract_features", "select_strategy")
    g.add_conditional_edges("select_strategy", lambda s: f"execute_{s['selection']['strategy']}",
                            {f"execute_{f}": f"execute_{f}" for f in families})
    for f in families:
        g.add_edge(f"execute_{f}", "evaluate")
    g.add_edge("evaluate", "report")
    g.add_edge("report", END)
    compiled = g.compile()
    return compiled


def run_subject(graph, subject: str) -> dict:
    return graph.invoke({"subject": subject, "status": "running", "decision_log": []})


def save_record(state: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"agent_record_{state['subject']}.json"
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_subject_data(dataset: str, subject: int, processed_dir: Path | None = None,
                      label_dir: Path | None = None, include_test_labels: bool = False
                      ) -> tuple[dict, cu.Target, np.ndarray | dict | None]:
    """Load one held-out target and its source subjects using the existing dataset loaders.

    Target labels are returned separately so callers can keep them out of selector
    setup and provide them only to the graph's final evaluation node.
    """
    if dataset not in {"bci2a", "openbmi"}:
        raise ValueError(f"unsupported dataset {dataset!r}; choose 'bci2a' or 'openbmi'")
    maximum = 9 if dataset == "bci2a" else 54
    if not isinstance(subject, int) or isinstance(subject, bool) or not 1 <= subject <= maximum:
        raise ValueError(f"subject must be between 1 and {maximum} for {dataset}")
    try:
        subjects = list(range(1, maximum + 1))
        if dataset == "bci2a":
            sources_all, targets, y_tests = cu.load_bci2a(
                subjects, processed_dir, label_dir, include_test_labels=include_test_labels)
        else:
            sources_all, targets, y_tests = cu.load_openbmi(
                subjects, processed_dir, "both", None, include_test_labels=include_test_labels)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"required {dataset} data file is missing: {exc}") from exc
    except (ValueError, KeyError) as exc:
        raise ValueError(f"could not load {dataset} subject data: {exc}") from exc
    if subject not in sources_all or subject not in targets or subject not in y_tests:
        raise ValueError(f"loader did not return all required data for {dataset} subject {subject}")
    sources = {key: value for key, value in sources_all.items() if key != subject}
    labels = y_tests[subject]
    if labels is not None and not isinstance(labels, dict):
        labels = np.asarray(labels)
    return sources, targets[subject], labels


def load_target_test_labels(dataset: str, subject: int, processed_dir: Path | None = None,
                            label_dir: Path | None = None):
    """Load scoring labels lazily; callers invoke this only from final evaluation."""
    if dataset == "bci2a":
        from src.csp_lda_baseline import BINARY_CLASSES, LABEL_DIR, PROCESSED_DIR, _load_and_validate
        from src.uda_csp_lda import adaptation_mask
        session = _load_and_validate(f"A{subject:02d}E", Path(processed_dir or PROCESSED_DIR),
                                     Path(label_dir or LABEL_DIR))
        mask = adaptation_mask(session["rejected"], "exclude")
        y = np.asarray(session["y"])[mask]
        return {"y": y, "binary_mask": np.isin(y, BINARY_CLASSES)}
    if dataset == "openbmi":
        path = Path(processed_dir or PROJECT_ROOT / "data" / "processed" / "openbmi") / f"S{subject:02d}_sess2.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing processed target-label file: {path}")
        with np.load(path, allow_pickle=False) as saved:
            y = np.asarray(saved["y"])
            phase = np.asarray(saved["phase"])
            rejected = np.asarray(saved["rejected"], dtype=bool)
        return y[np.isin(phase, (0, 1)) & ~rejected]
    raise ValueError(f"unsupported dataset {dataset!r}")


def _lazy_test_label_provider(dataset: str, subject: int, processed_dir: Path | None,
                              label_dir: Path | None):
    """Return a memoized provider that reads target labels only on first evaluation."""
    cache = []

    def provide():
        if not cache:
            cache.append(load_target_test_labels(dataset, subject, processed_dir, label_dir))
        return cache[0]
    return provide


def prepare_selector(mode: str = "fixed", fixed_strategy: str = "ea", families=None,
                     outcomes_path: Path | None = None, descriptors_path: Path | None = None,
                     held_out: int | None = None) -> Selector:
    """Create the requested selector, validating files before conservative setup."""
    families = tuple(families or ("none", "ea", "ea_near", "ts_ra"))
    if mode == "fixed":
        if fixed_strategy not in families or fixed_strategy not in cu.PREDICTORS:
            raise ValueError(f"fixed strategy {fixed_strategy!r} is not in the allowed families")
        return fixed_selector(fixed_strategy)
    if mode != "conservative":
        raise ValueError(f"unsupported selector mode {mode!r}; choose 'fixed' or 'conservative'")
    if outcomes_path is None or descriptors_path is None:
        raise ValueError("conservative mode requires outcomes_path and descriptors_path")
    if held_out is None:
        raise ValueError("conservative mode requires the held-out subject id")
    outcomes_path, descriptors_path = Path(outcomes_path), Path(descriptors_path)
    for path in (outcomes_path, descriptors_path):
        if not path.is_file():
            raise FileNotFoundError(f"required selector file does not exist: {path}")
    try:
        with np.load(descriptors_path, allow_pickle=False) as data:
            required_arrays = {"subjects", "feats", "log_ref"}
            missing = required_arrays - set(data.files)
            if missing:
                raise ValueError(f"descriptor file is missing arrays: {sorted(missing)}")
            subject_ids = data["subjects"].tolist()
            feats, log_refs = data["feats"], data["log_ref"]
            if len(subject_ids) != len(feats) or len(subject_ids) != len(log_refs):
                raise ValueError("descriptor arrays have inconsistent subject counts")
            descriptors = {
                int(s): (dict(zip(se.FEATURES[:4], feats[i].tolist())), log_refs[i].copy())
                for i, s in enumerate(subject_ids)
            }
        with outcomes_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"cannot read selector inputs: {exc}") from exc
    try:
        return conservative_from_tables(rows, descriptors, families, held_out)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid selector outcome/descriptor data: {exc}") from exc


def run_agent(dataset: str, subject: int, mode: str = "fixed", fixed_strategy: str = "ea",
              families=None, outcomes_path: Path | None = None,
              descriptors_path: Path | None = None, processed_dir: Path | None = None,
              label_dir: Path | None = None, score: bool = True) -> dict:
    """Load data, prepare a selector, execute the graph, and return its structured state.

    This function performs no printing or saving. Target labels are held in a
    separate closure and are provided only to the final evaluation node.
    """
    families = tuple(families or ("none", "ea", "ea_near", "ts_ra"))
    sources, target, _ = load_subject_data(
        dataset, subject, processed_dir, label_dir, include_test_labels=False)
    selector = prepare_selector(mode, fixed_strategy, families, outcomes_path,
                                 descriptors_path, subject)
    protocol = ("Session T unlabeled adaptation -> Session E evaluation" if dataset == "bci2a"
                else "OpenBMI session 1 adaptation -> session 2 evaluation (phases=both)")
    label_provider = _lazy_test_label_provider(dataset, subject, processed_dir, label_dir) if score else None
    graph = build_graph(
        sources, target, selector, families,
        label_provider, dataset=dataset, protocol=protocol,
    )
    return run_subject(graph, f"{dataset}_S{subject:02d}")


def _fresh_sources(sources: dict) -> dict:
    """Copy source wrappers and clear memoized caches while sharing read-only arrays."""
    fresh = {}
    for key, source in sources.items():
        cloned = copy.copy(source)
        cloned._cache = {}
        fresh[key] = cloned
    return fresh


def compare_agent_to_fixed_ea(dataset: str, subject: int, mode: str = "fixed",
                              fixed_strategy: str = "ea", families=None,
                              outcomes_path: Path | None = None,
                              descriptors_path: Path | None = None,
                              processed_dir: Path | None = None,
                              label_dir: Path | None = None,
                              score: bool = True) -> dict:
    """Compare selector execution with fixed EA on one shared data load.

    In no-score mode, loaders do not read target test labels and both graph runs
    receive no label provider. In scored mode, labels are supplied only to each
    graph's final evaluate node.
    """
    families = tuple(families or ("none", "ea", "ea_near", "ts_ra"))
    if "ea" not in families:
        raise ValueError("families must include 'ea' for the fixed-EA comparison")
    sources, target, _ = load_subject_data(
        dataset, subject, processed_dir, label_dir, include_test_labels=False)
    selector = prepare_selector(mode, fixed_strategy, families, outcomes_path,
                                descriptors_path, subject)
    protocol = ("Session T unlabeled adaptation -> Session E evaluation" if dataset == "bci2a"
                else "OpenBMI session 1 adaptation -> session 2 evaluation (phases=both)")
    label_provider = _lazy_test_label_provider(dataset, subject, processed_dir, label_dir) if score else None

    def execute(run_selector):
        graph = build_graph(_fresh_sources(sources), target, run_selector, families,
                            label_provider, dataset=dataset, protocol=protocol)
        return run_subject(graph, f"{dataset}_S{subject:02d}")

    selected_run = execute(selector)
    baseline_run = execute(fixed_selector("ea"))
    selected_metrics = selected_run.get("metrics", {})
    baseline_metrics = baseline_run.get("metrics", {})
    selected_ba = selected_metrics.get("balanced_accuracy")
    baseline_ba = baseline_metrics.get("balanced_accuracy")
    difference = None if selected_ba is None or baseline_ba is None else (selected_ba - baseline_ba) * 100.0
    if selected_run.get("selection", {}).get("strategy") == "ea":
        if selected_run.get("prediction", {}).get("prediction_digest") != baseline_run.get("prediction", {}).get("prediction_digest"):
            raise RuntimeError("EA-selected and fixed-EA runs produced different predictions")
        if selected_metrics != baseline_metrics:
            raise RuntimeError("EA-selected and fixed-EA runs produced different evaluation metrics")
    return {
        "dataset": dataset,
        "subject": subject,
        "selected_strategy": selected_run.get("selection", {}).get("strategy"),
        "baseline_strategy": "ea",
        "status": {"selected": selected_run.get("status"), "fixed_ea": baseline_run.get("status")},
        "metrics": {
            "selected": {"balanced_accuracy": selected_ba, "cohen_kappa": selected_metrics.get("kappa")},
            "fixed_ea": {"balanced_accuracy": baseline_ba, "cohen_kappa": baseline_metrics.get("kappa")},
            "balanced_accuracy_difference_pp": difference,
        },
        "runs": {"selected": selected_run, "fixed_ea": baseline_run},
        "decision_logs": {"selected": selected_run.get("decision_log", []),
                          "fixed_ea": baseline_run.get("decision_log", [])},
        "scored": bool(score),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["bci2a", "openbmi"], required=True)
    p.add_argument("--subject", type=int, required=True, help="held-out target subject")
    p.add_argument("--mode", choices=["fixed", "conservative"], default="fixed")
    p.add_argument("--fixed-strategy", default="ea")
    p.add_argument("--families", nargs="+", default=["none", "ea", "ea_near", "ts_ra"])
    p.add_argument("--outcomes", type=Path, help="selector_outcomes_*.csv (needed for conservative)")
    p.add_argument("--descriptors", type=Path, help="selector_descriptors_*.npz (needed for conservative)")
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--label-dir", type=Path, default=None)
    p.add_argument("--no-score", action="store_true", help="do not read test labels (no metrics)")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "agent")
    a = p.parse_args(argv)

    try:
        state = run_agent(a.dataset, a.subject, a.mode, a.fixed_strategy, a.families,
                          a.outcomes, a.descriptors, a.processed_dir, a.label_dir,
                          score=not a.no_score)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    path = save_record(state, a.out_dir)
    for step in state["decision_log"]:
        print(json.dumps(step, ensure_ascii=False))
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
