"""Tests for src.models (scikit-learn pipelines)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import features as ft
from src import models


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, len(ft.NUMERIC_FEATURES))), columns=ft.NUMERIC_FEATURES)
    X["neutral"] = rng.integers(0, 2, n)
    X["tournament_category"] = rng.choice(["friendly", "qualification", "world_cup"], n)
    X.iloc[::17, 3] = np.nan  # missing history must be handled
    y = np.where(X["elo_diff"] > 0.3, "H", np.where(X["elo_diff"] < -0.3, "A", "D"))
    return X, pd.Series(y)


def test_candidate_models_cover_the_four_algorithms_and_a_baseline():
    names = set(models.candidate_models())
    assert {"logistic_regression", "decision_tree", "random_forest", "gradient_boosting"} <= names
    assert "baseline_most_frequent" in names


@pytest.mark.parametrize("name", list(models.candidate_models()))
def test_every_model_is_a_pipeline_that_fits_and_predicts_probabilities(name, xy):
    X, y = xy
    pipe = models.candidate_models()[name]
    assert isinstance(pipe, Pipeline)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1)
    assert set(pipe.predict(X)) <= {"H", "D", "A"}


def test_preprocessing_is_fitted_on_training_data_only(xy):
    X, y = xy
    train, test = X.iloc[:200].copy(), X.iloc[200:].copy()
    train["tournament_category"] = "friendly"
    test["tournament_category"] = "continental"  # category never seen in training
    pipe = models.make_pipeline(models.LogisticRegression(max_iter=500))
    pipe.fit(train, y.iloc[:200])
    encoder = pipe.named_steps["preprocess"].named_transformers_["categorical"]
    assert [list(c) for c in encoder.categories_] == [["friendly"]]
    scaler = pipe.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(train[ft.NUMERIC_FEATURES[0]].mean())
    assert len(pipe.predict(test)) == len(test)  # unknown category does not crash


def test_pipeline_rejects_missing_feature_column(xy):
    X, y = xy
    pipe = models.make_pipeline(models.LogisticRegression(max_iter=500)).fit(X, y)
    with pytest.raises(ValueError):
        pipe.predict(X.drop(columns="elo_diff"))
