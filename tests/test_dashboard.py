"""Open the whole dashboard on synthetic data and check that no part of it raises."""
from pathlib import Path

import pytest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def _open():
    st = pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_dashboard_with_only_features(backfilled):
    at = _open()
    assert any("No forecast" in i.value for i in at.info)


def test_dashboard_with_all_tables(backfilled):
    pytest.importorskip("langgraph")
    from agentweather.pipelines import agent_run
    from agentweather.registry import get_registry
    from agentweather.storage import get_store
    from agentweather.training.train import run_training

    run_training(get_store(), get_registry(), metrics=["temp"])
    agent_run.run()
    at = _open()
    for page in at.sidebar.radio[0].options:                  # open every page of the menu
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
