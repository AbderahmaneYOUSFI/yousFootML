"""Tests for src.training and the src.pipeline command line."""
import numpy as np
import pandas as pd
import pytest

from src import features as ft
from src import pipeline, training


@pytest.fixture
def feature_data():
    rng = np.random.default_rng(5)
    dates = pd.date_range("2000-01-01", "2025-12-31", periods=600)
    X = pd.DataFrame(rng.normal(size=(len(dates), len(ft.NUMERIC_FEATURES))), columns=ft.NUMERIC_FEATURES)
    X["neutral"] = rng.integers(0, 2, len(dates))
    X["tournament_category"] = rng.choice(["friendly", "qualification"], len(dates))
    X["date"] = dates
    X["result"] = np.where(X["elo_diff"] > 0.4, "H", np.where(X["elo_diff"] < -0.4, "A", "D"))
    return X


def test_train_and_evaluate_selects_on_cv_and_reports_test_metrics(feature_data):
    final_model, proba_model, report = training.train_and_evaluate(
        feature_data, n_iter=1, n_splits=2, log=lambda *_: None)
    assert report["final_model"] == max(report["cv_f1_macro"], key=report["cv_f1_macro"].get)
    assert report["test_period"][0] >= "2024-01-01"
    assert set(report["test_metrics_after"]) == set(report["best_params"])
    assert proba_model.named_steps["classifier"].get_params().get("class_weight") is None
    sample = feature_data[ft.FEATURE_COLUMNS].head(3)
    assert np.allclose(proba_model.predict_proba(sample).sum(axis=1), 1)
    assert len(final_model.predict(sample)) == 3


def test_train_and_evaluate_rejects_empty_test_period(feature_data):
    with pytest.raises(ValueError):
        training.train_and_evaluate(feature_data[feature_data["date"] < "2024-01-01"], n_iter=1, n_splits=2,
                                    log=lambda *_: None)


def test_pipeline_cli_rejects_invalid_n_iter():
    with pytest.raises(SystemExit):
        pipeline.main(["--n-iter", "0"])


def test_pipeline_cli_reports_missing_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "RAW_DIR", tmp_path)
    assert pipeline.main(["--skip-download"]) == 1
    assert "not found" in capsys.readouterr().err
