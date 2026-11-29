"""Hosted startup sequencing and caching without downloads or model calls."""

from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.Data import ingesta
from src.Rag import busqueda


@pytest.fixture
def hosted_startup(monkeypatch):
    st.cache_resource.clear()
    prepare = Mock(return_value={"still_missing": []})
    search = Mock(return_value=(object(), object()))
    launch = Mock(side_effect=lambda *args, **kwargs: st.success("Test app launched"))
    monkeypatch.setattr(ingesta, "prepare_notebook_data", prepare)
    monkeypatch.setattr(busqueda, "load_search_resources", search)
    monkeypatch.setattr("runpy.run_path", launch)
    yield prepare, search, launch
    st.cache_resource.clear()


def test_hosted_setup_is_reused_across_reruns(hosted_startup):
    prepare, search, launch = hosted_startup
    app = AppTest.from_file(PROJECT_ROOT / "app_deploy/streamlit_app.py").run()
    assert not app.exception
    assert any(item.value == "Test app launched" for item in app.success)
    app.run()
    prepare.assert_called_once()
    search.assert_called_once()
    assert launch.call_count == 2
    assert prepare.call_args.args[0]  # Catalogue registrations were supplied.
    assert launch.call_args.args[0] == str(PROJECT_ROOT / "app.py")


def test_failed_setup_stops_app_and_can_retry(hosted_startup):
    prepare, search, launch = hosted_startup
    prepare.side_effect = RuntimeError("Download unavailable")
    app = AppTest.from_file(PROJECT_ROOT / "app_deploy/streamlit_app.py").run()
    assert not app.exception
    assert app.error
    launch.assert_not_called()
    search.assert_not_called()
    prepare.side_effect = None
    app.button[0].click().run()
    assert not app.exception
    assert any(item.value == "Test app launched" for item in app.success)
    launch.assert_called_once()


def test_partial_coverage_is_visible_before_app_launch(hosted_startup):
    prepare, _, launch = hosted_startup
    prepare.return_value = {"still_missing": ["65222"]}
    app = AppTest.from_file(PROJECT_ROOT / "app_deploy/streamlit_app.py").run()
    assert not app.exception
    assert any("65222" in item.value for item in app.warning)
    launch.assert_called_once()


def test_fresh_host_restores_valid_rules_snapshot_before_preparation(hosted_startup, monkeypatch, tmp_path):
    from src import config
    from src.Cascades.reglas import load_drug_info
    from src.main import load_catalogue

    destination = tmp_path / "processed" / "prescriptions.json"
    monkeypatch.setattr(config, "PRESCRIPTIONS_FILE", destination)
    prepare, _, launch = hosted_startup

    def check_restored_snapshot(registrations):
        codes = load_drug_info(destination)
        assert set(load_catalogue()) <= codes.keys()
        assert codes["68339"]["active_ingredients"] == codes["85780"]["active_ingredients"]
        assert not destination.with_suffix(".json.tmp").exists()
        return {"still_missing": []}

    prepare.side_effect = check_restored_snapshot
    app = AppTest.from_file(PROJECT_ROOT / "app_deploy/streamlit_app.py").run()
    assert not app.exception
    assert not app.error
    prepare.assert_called_once()
    launch.assert_called_once()
