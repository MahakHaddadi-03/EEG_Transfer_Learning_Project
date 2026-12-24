"""Lightweight tests for pure dashboard configuration helpers."""

import pytest

import app


def test_subject_options_match_loader_ranges():
    assert app.subject_options("bci2a") == list(range(1, 10))
    assert app.subject_options("openbmi") == list(range(1, 55))
    with pytest.raises(ValueError, match="Unsupported dataset"):
        app.subject_options("other")


def test_conservative_family_set_matches_prepared_selector_tables():
    assert app.selector_families("conservative") == ("none", "ea", "ea_near", "ts_ra")
    assert set(app.selector_families("conservative")) <= set(app.cu.PREDICTORS)
    with pytest.raises(ValueError, match="Unsupported selector mode"):
        app.selector_families("oracle")


def test_fixed_mode_exposes_only_implemented_predictors():
    assert set(app.selector_families("fixed")) == set(app.cu.PREDICTORS)


def test_metric_percent_preserves_missing_values():
    assert app.metric_percent(0.625) == pytest.approx(62.5)
    assert app.metric_percent(None) is None


def test_default_conservative_input_files_exist_for_both_datasets():
    for dataset in ("bci2a", "openbmi"):
        outcomes, descriptors = app.conservative_inputs(dataset)
        assert outcomes.is_file()
        assert descriptors.is_file()


def test_dashboard_has_no_persian_or_rtl_direction_text():
    source = (app.ROOT / "app.py").read_text(encoding="utf-8")
    assert not any("\u0600" <= char <= "\u06ff" for char in source)
    assert "direction: ltr" in source
    assert "direction: rtl" not in source


def test_selection_summary_and_outcome_note():
    stayed = {"policy": "conservative", "strategy": "ea", "switched": False, "margin": 0.02}
    moved = {"policy": "conservative", "strategy": "ts_ra", "switched": True, "margin": 0.02}
    assert "Stayed with EA" in app.selection_summary(stayed)
    assert "ts_ra" in app.selection_summary(moved)
    assert app.outcome_note(stayed, 0.0)[0] == "info"
    assert app.outcome_note(moved, 3.0)[0] == "success"
    assert app.outcome_note(moved, -8.5)[0] == "warning"
    assert app.outcome_note(moved, None)[0] == "info"


def test_dashboard_renders_without_error_before_any_run():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    labels = [s.label for s in at.sidebar.selectbox]
    assert "Fixed Strategy" in labels
    at.sidebar.selectbox[2].select("Conservative").run()
    labels = [s.label for s in at.sidebar.selectbox]
    assert "Default Strategy" not in labels and "Fixed Strategy" not in labels
