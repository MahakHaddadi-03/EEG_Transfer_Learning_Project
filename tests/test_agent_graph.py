"""Tests for the LangGraph orchestration. Run: python -m pytest tests/test_agent_graph.py -q"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src import agent_graph as ag
from src import cov_uda as cu
from src import selector_eval as se

def make_world(n_sub=6, ch=8, samples=200, seed=0):
    rng = np.random.default_rng(seed)
    S, T, Y = {}, {}, {}
    for s in range(1, n_sub + 1):
        A = rng.normal(size=(ch, ch)) * 0.3 + np.eye(ch) * rng.uniform(0.5, 3)

        def mk():
            y = np.tile([0, 1], 30)
            z = rng.normal(size=(60, ch, samples))
            z[y == 0, 0] *= 1.6
            z[y == 1, 1] *= 1.6
            return cu.trial_covariances(np.einsum("cd,tds->tcs", A, z)), y

        c1, y1 = mk()
        c2, y2 = mk()
        S[s] = cu.Source(f"S{s}", c1, c1, y1)
        T[s] = cu.Target(f"S{s}", c1, c2)
        Y[s] = y2
    return S, T, Y



FAM = ("none", "ea", "ts_ra")


def _graph(selector=None, labels=True, seed=0, target_override=None):
    S, T, Y = make_world(n_sub=6, seed=seed)
    held = 1
    sources = {s: v for s, v in S.items() if s != held}
    tgt = target_override or T[held]
    provider = (lambda: Y[held]) if labels else None
    return ag.build_graph(sources, tgt, selector or ag.fixed_selector("ea"), FAM, provider), Y[held]


def test_target_has_no_label_field():
    assert "y" not in {f.name for f in dataclasses.fields(cu.Target)}


def test_default_run_follows_the_expected_path_and_scores():
    graph, _ = _graph()
    st = ag.run_subject(graph, "demo")
    nodes = [d["node"] for d in st["decision_log"]]
    assert nodes == ["validate_input", "extract_features", "select_strategy", "execute_ea", "evaluate", "report"]
    assert st["status"] == "ok" and st["selection"]["strategy"] == "ea"
    assert 0.0 <= st["metrics"]["balanced_accuracy"] <= 1.0


def test_routing_executes_exactly_the_selected_strategy():
    graph, _ = _graph(selector=ag.fixed_selector("ts_ra"))
    st = ag.run_subject(graph, "demo")
    assert [d["node"] for d in st["decision_log"]].count("execute_ts_ra") == 1
    assert not any(d["node"] in ("execute_ea", "execute_none") for d in st["decision_log"])


def test_graph_result_equals_calling_the_algorithm_directly():
    S, T, Y = make_world(n_sub=6, seed=3)
    sources = {s: v for s, v in S.items() if s != 1}
    graph = ag.build_graph(sources, T[1], ag.fixed_selector("ea"), FAM, lambda: Y[1])
    st = ag.run_subject(graph, "demo")
    y_pred, _ = cu.PREDICTORS["ea"]([sources[s] for s in sorted(sources)], T[1])
    from sklearn.metrics import balanced_accuracy_score
    assert st["metrics"]["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(Y[1], y_pred))


def test_no_labels_means_no_scoring_and_labels_not_in_state():
    graph, _ = _graph(labels=False)
    st = ag.run_subject(graph, "demo")
    assert st["metrics"] == {} and st["status"] == "ok"
    assert "y" not in st and "labels" not in st


def test_label_provider_is_called_only_after_prediction():
    S, T, Y = make_world(n_sub=6, seed=4)
    sources = {s: v for s, v in S.items() if s != 1}
    calls = []

    def provider():
        calls.append("labels")
        return Y[1]

    sel = ag.fixed_selector("ea")

    def spy(x):
        assert calls == []  # selection happens before any label access
        return sel(x)

    graph = ag.build_graph(sources, T[1], spy, FAM, provider)
    ag.run_subject(graph, "demo")
    assert calls == ["labels"]


def test_selector_decision_is_invariant_to_target_test_labels():
    S, T, Y = make_world(n_sub=6, seed=41)
    sources = {s: v for s, v in S.items() if s != 1}
    decisions = []
    for labels in (Y[1], 1 - Y[1]):
        graph = ag.build_graph(
            sources, T[1], ag.fixed_selector("ts_ra"), FAM,
            label_provider=lambda labels=labels: labels,
        )
        state = ag.run_subject(graph, "label-invariance")
        decisions.append(state["selection"]["strategy"])
    assert decisions == ["ts_ra", "ts_ra"]


def test_selector_receives_only_features_before_label_provider_is_called():
    S, T, Y = make_world(n_sub=6, seed=42)
    sources = {s: v for s, v in S.items() if s != 1}
    label_calls = []
    seen = []

    def provider():
        label_calls.append("called")
        return Y[1]

    def selector(features):
        assert label_calls == []
        assert isinstance(features, np.ndarray)
        assert features.shape == (len(se.FEATURES),)
        seen.append(features.copy())
        return "ea", {"policy": "test"}

    graph = ag.build_graph(sources, T[1], selector, FAM, provider)
    state = ag.run_subject(graph, "isolation")
    assert state["selection"]["strategy"] == "ea"
    assert len(seen) == 1 and label_calls == ["called"]


def test_invalid_input_aborts_before_any_prediction():
    S, T, Y = make_world(n_sub=6, seed=5)
    bad = cu.Target("bad", T[1].cov_adapt[:5], T[1].cov_test)  # too few unlabeled trials
    graph, _ = _graph(target_override=bad, seed=5)
    st = ag.run_subject(graph, "bad")
    assert st["status"] == "aborted"
    assert [d["node"] for d in st["decision_log"]] == ["validate_input", "report"]
    assert "selection" not in st


def test_nan_input_is_rejected():
    S, T, Y = make_world(n_sub=6, seed=6)
    covs = T[1].cov_adapt.copy()
    covs[0, 0, 0] = np.nan
    graph, _ = _graph(target_override=cu.Target("nan", covs, T[1].cov_test), seed=6)
    st = ag.run_subject(graph, "nan")
    assert st["status"] == "aborted" and any("non-finite" in p for p in st["validation"]["problems"])


def test_unknown_strategy_from_selector_is_an_error():
    graph, _ = _graph(selector=lambda x: ("magic", {}))
    with pytest.raises(ValueError):
        ag.run_subject(graph, "demo")


def test_conservative_selector_from_tables_returns_valid_family_and_logs_margin():
    S, T, Y = make_world(n_sub=8, seed=7)
    rows = se.nested_outcomes(S, T, Y, families=FAM, verbose=False)
    desc = {j: se.subject_descriptor(T[j].cov_adapt) for j in S}
    held = 2
    sel = ag.conservative_from_tables(rows, desc, FAM, held)
    sources = {s: v for s, v in S.items() if s != held}
    graph = ag.build_graph(sources, T[held], sel, FAM, lambda: Y[held])
    st = ag.run_subject(graph, "demo")
    assert st["selection"]["strategy"] in FAM
    assert st["selection"]["policy"] == "conservative" and "margin" in st["selection"]
    assert st["selection"]["n_training_subjects"] == 7


def test_conservative_selector_rejects_incomplete_outcome_rows():
    S, T, Y = make_world(n_sub=6, seed=43)
    rows = se.nested_outcomes(S, T, Y, families=FAM, verbose=False)
    rows = [r for r in rows if not (r["held_out"] == 2 and r["subject"] == 3 and r["strategy"] == "ts_ra")]
    desc = {j: se.subject_descriptor(T[j].cov_adapt) for j in S}
    with pytest.raises(ValueError, match="lacks one or more"):
        ag.conservative_from_tables(rows, desc, FAM, 2)


def test_load_subject_data_uses_dataset_loader_and_excludes_target(monkeypatch):
    S, T, Y = make_world(n_sub=6, seed=51)
    calls = []

    def fake_openbmi(subjects, processed_dir, phases, max_abs_uv, include_test_labels=True):
        calls.append((subjects, processed_dir, phases, max_abs_uv, include_test_labels))
        return S, T, Y

    monkeypatch.setattr(cu, "load_openbmi", fake_openbmi)
    sources, target, labels = ag.load_subject_data("openbmi", 2, Path("unused"), include_test_labels=True)
    assert 2 not in sources and target is T[2]
    np.testing.assert_array_equal(labels, Y[2])
    assert calls[0][2:] == ("both", None, True)


def test_run_agent_returns_state_without_printing_or_scoring_when_disabled(monkeypatch, capsys):
    S, T, Y = make_world(n_sub=6, seed=52)
    calls = []
    monkeypatch.setattr(ag, "load_subject_data", lambda *a, **k: (
        {s: v for s, v in S.items() if s != 1}, T[1], Y[1]))
    original = ag.prepare_selector

    def selector_factory(*args, **kwargs):
        calls.append("selector")
        return original("fixed", "ea", FAM)

    monkeypatch.setattr(ag, "prepare_selector", selector_factory)
    state = ag.run_agent("bci2a", 1, families=FAM, score=False)
    assert state["status"] == "ok" and state["metrics"] == {}
    assert state["validation"]["dataset"] == "bci2a"
    assert calls == ["selector"] and capsys.readouterr().out == ""


def test_cli_delegates_to_public_api_and_keeps_record_output(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_run_agent(*args, **kwargs):
        calls.append((args, kwargs))
        return {"subject": "openbmi_S03", "decision_log": []}

    monkeypatch.setattr(ag, "run_agent", fake_run_agent)
    ag.main(["--dataset", "openbmi", "--subject", "3", "--no-score", "--out-dir", str(tmp_path)])
    assert calls and calls[0][0][:2] == ("openbmi", 3)
    assert (tmp_path / "agent_record_openbmi_S03.json").is_file()
    assert "[saved]" in capsys.readouterr().out


def test_load_subject_data_rejects_invalid_dataset_and_subject():
    with pytest.raises(ValueError, match="unsupported dataset"):
        ag.load_subject_data("unknown", 1)
    with pytest.raises(ValueError, match="between 1 and 9"):
        ag.load_subject_data("bci2a", 10)


def test_comparison_loads_once_and_isolates_source_caches(monkeypatch):
    S, T, Y = make_world(n_sub=6, seed=61)
    loads, source_wrappers, arrays = [], [], []

    def fake_load(dataset, subject, processed_dir, label_dir, include_test_labels):
        loads.append((dataset, subject, include_test_labels))
        return {s: v for s, v in S.items() if s != subject}, T[subject], None

    def fake_predict(sources, target):
        source_wrappers.append(sources[0])
        arrays.append(sources[0].cov_train)
        sources[0]._cache["run_marker"] = len(source_wrappers)
        return np.zeros(len(target.cov_test), dtype=int), {}

    monkeypatch.setattr(ag, "load_subject_data", fake_load)
    monkeypatch.setattr(ag, "prepare_selector", lambda *a, **k: ag.fixed_selector("none"))
    monkeypatch.setitem(cu.PREDICTORS, "none", fake_predict)
    monkeypatch.setitem(cu.PREDICTORS, "ea", fake_predict)
    result = ag.compare_agent_to_fixed_ea("openbmi", 1, families=("none", "ea"), score=False)
    assert loads == [("openbmi", 1, False)]
    assert len(source_wrappers) == 2 and source_wrappers[0] is not source_wrappers[1]
    assert source_wrappers[0]._cache != source_wrappers[1]._cache
    assert arrays[0] is arrays[1]  # EEG arrays are shared, not copied or altered
    assert result["metrics"]["balanced_accuracy_difference_pp"] is None
    assert result["metrics"]["selected"]["balanced_accuracy"] is None


def test_comparison_never_loads_target_labels_in_no_score_mode(monkeypatch):
    S, T, Y = make_world(n_sub=6, seed=62)
    calls = []

    def fake_load(dataset, subject, processed_dir, label_dir, include_test_labels):
        calls.append(include_test_labels)
        return {s: v for s, v in S.items() if s != subject}, T[subject], None

    monkeypatch.setattr(ag, "load_subject_data", fake_load)
    monkeypatch.setattr(ag, "prepare_selector", lambda *a, **k: ag.fixed_selector("ea"))
    monkeypatch.setattr(ag, "load_target_test_labels", lambda *a, **k: pytest.fail("labels were loaded"))
    result = ag.compare_agent_to_fixed_ea("bci2a", 1, families=("ea",), score=False)
    assert calls == [False]
    assert result["scored"] is False


def test_comparison_ea_selection_matches_fixed_ea(monkeypatch):
    S, T, Y = make_world(n_sub=6, seed=63)
    monkeypatch.setattr(ag, "load_subject_data", lambda *a, **k: (
        {s: v for s, v in S.items() if s != 1}, T[1], None))
    monkeypatch.setattr(ag, "prepare_selector", lambda *a, **k: ag.fixed_selector("ea"))
    monkeypatch.setattr(ag, "load_target_test_labels", lambda *a, **k: pytest.fail("unexpected scoring"))
    result = ag.compare_agent_to_fixed_ea("openbmi", 1, families=("ea",), score=False)
    assert result["selected_strategy"] == "ea"
    assert result["runs"]["selected"]["prediction"] == result["runs"]["fixed_ea"]["prediction"]


def test_comparison_final_evaluation_reports_metric_difference(monkeypatch):
    S, T, Y = make_world(n_sub=6, seed=64)
    labels = Y[1]
    monkeypatch.setattr(ag, "load_subject_data", lambda *a, **k: (
        {s: v for s, v in S.items() if s != 1}, T[1], None))
    monkeypatch.setattr(ag, "prepare_selector", lambda *a, **k: ag.fixed_selector("none"))
    label_calls = []
    monkeypatch.setattr(ag, "load_target_test_labels", lambda *a, **k: (label_calls.append("final") or labels))

    def pred_none(sources, target):
        assert label_calls == []
        return labels.copy(), {}

    def pred_ea(sources, target):
        assert label_calls == ["final"]
        return 1 - labels, {}

    monkeypatch.setitem(cu.PREDICTORS, "none", pred_none)
    monkeypatch.setitem(cu.PREDICTORS, "ea", pred_ea)
    result = ag.compare_agent_to_fixed_ea("bci2a", 1, families=("none", "ea"), score=True)
    assert label_calls == ["final"]
    assert result["metrics"]["selected"]["balanced_accuracy"] == 1.0
    assert result["metrics"]["fixed_ea"]["balanced_accuracy"] == 0.0
    assert result["metrics"]["balanced_accuracy_difference_pp"] == 100.0


def test_record_is_saved_as_json(tmp_path):
    graph, _ = _graph()
    st = ag.run_subject(graph, "demo_S01")
    path = ag.save_record(st, tmp_path)
    import json
    assert json.loads(path.read_text(encoding="utf-8"))["subject"] == "demo_S01"
