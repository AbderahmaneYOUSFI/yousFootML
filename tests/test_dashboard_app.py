"""Integration test: run the Streamlit dashboard headlessly on the real data and model."""
import pytest

from src.download_data import PROJECT_ROOT
from src.predict import PROBA_MODEL_PATH
from src.preprocessing import CLEAN_RESULTS_PATH

pytestmark = pytest.mark.skipif(
    not (CLEAN_RESULTS_PATH.exists() and PROBA_MODEL_PATH.exists()),
    reason="needs data/processed/results_clean.csv and models/proba_model.joblib",
)


@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=300).run()


def test_dashboard_renders_without_exception(app):
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert {"Matchs", "Elo actuel"} <= set(labels)
    assert {"Victoire France", "Match nul", "Victoire Brazil"} <= set(labels)


def test_dashboard_prediction_probabilities_sum_to_100(app):
    values = {m.label: m.value for m in app.metric}
    total = sum(int(values[k].rstrip("%")) for k in ["Victoire France", "Match nul", "Victoire Brazil"])
    assert 99 <= total <= 101  # rounded percentages


def test_dashboard_head_to_head_and_empty_period(app):
    app.multiselect[0].set_value(["France", "Germany"]).run()
    assert not app.exception
    assert any(m.label == "Victoires Germany" for m in app.metric)
    app.slider[0].set_value((1872, 1880)).run()
    assert not app.exception
    assert any("Aucun match" in info.value for info in app.info)
