"""Tests for src.evaluation and the hyperparameter search of src.models."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from src import evaluation, models
from src import features as ft


@pytest.fixture
def xy():
    rng = np.random.default_rng(1)
    n = 400
    X = pd.DataFrame(rng.normal(size=(n, len(ft.NUMERIC_FEATURES))), columns=ft.NUMERIC_FEATURES)
    X["neutral"] = rng.integers(0, 2, n)
    X["tournament_category"] = rng.choice(["friendly", "qualification"], n)
    y = pd.Series(np.where(X["elo_diff"] > 0.4, "H", np.where(X["elo_diff"] < -0.4, "A", "D")))
    return X, y


def test_classification_metrics_on_known_predictions():
    y_true = ["H", "H", "D", "A"]
    y_pred = ["H", "D", "D", "H"]
    m = evaluation.classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.5)
    # per class: H p=1/2 r=1/2, D p=1/2 r=1, A p=0 r=0
    assert m["precision_macro"] == pytest.approx((0.5 + 0.5 + 0) / 3)
    assert m["recall_macro"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert set(m) >= {"accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"}


def test_per_class_report_has_one_row_per_class_in_h_d_a_order():
    report = evaluation.per_class_report(["H", "D", "A", "H"], ["H", "H", "A", "H"])
    assert report.index.tolist() == ["H", "D", "A"]
    assert report.loc["D", "recall"] == 0
    assert report.loc["H", "support"] == 2


def test_confusion_matrix_frame_uses_h_d_a_order():
    cm = evaluation.confusion_matrix_frame(["H", "D", "A"], ["H", "H", "A"])
    assert cm.index.tolist() == ["H", "D", "A"]
    assert cm.loc["D", "H"] == 1
    assert cm.to_numpy().sum() == 3


def test_evaluate_model_adds_log_loss_when_probabilities_are_available(xy):
    X, y = xy
    pipe = models.make_pipeline(models.LogisticRegression(max_iter=500)).fit(X, y)
    m = evaluation.evaluate_model(pipe, X, y)
    assert 0 < m["log_loss"] < 2
    assert m["accuracy"] > 0.5


def test_search_uses_time_series_split_and_f1_macro():
    search = models.make_search("logistic_regression", n_iter=2)
    assert isinstance(search.cv, TimeSeriesSplit)
    assert search.scoring == "f1_macro"
    assert search.refit is True


def test_time_series_folds_are_chronological():
    cv = models.make_search("decision_tree", n_iter=1).cv
    for train_idx, valid_idx in cv.split(np.arange(1000)):
        assert train_idx.max() < valid_idx.min()


@pytest.mark.parametrize("name", models.SEARCH_SPACES)
def test_every_search_space_is_valid_for_its_pipeline(name, xy):
    X, y = xy
    search = models.make_search(name, n_iter=1, n_splits=2)
    search.fit(X, y)
    assert set(search.predict(X)) <= {"H", "D", "A"}


def test_permutation_importance_covers_every_feature(xy):
    X, y = xy
    pipe = models.make_pipeline(models.LogisticRegression(max_iter=500)).fit(X, y)
    imp = evaluation.permutation_importances(pipe, X, y, n_repeats=2)
    assert set(imp.index) == set(ft.FEATURE_COLUMNS)
    assert imp.index[0] == "elo_diff"  # the target was built from it
