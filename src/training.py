"""Training, model selection and evaluation (same protocol as notebook 05)."""
from __future__ import annotations

import time

import pandas as pd
from sklearn.base import clone

from src import evaluation as ev
from src import features as ft
from src import models


def _round(metrics: dict) -> dict:
    return {k: round(float(v), 4) for k, v in metrics.items()}


def train_and_evaluate(data: pd.DataFrame, n_iter: int = 20, n_splits: int = 5, log=print):
    """Search hyperparameters on the train set, select on CV F1 macro, evaluate on the test set.

    ``data`` is the output of ``features.build_match_features`` (sorted by date).
    Returns ``(final_model, proba_model, report)``:
    - ``final_model``: best pipeline (classification, may use class weighting);
    - ``proba_model``: same pipeline without class weighting (calibrated probabilities, used by the API);
    - ``report``: JSON-serialisable dict of parameters and metrics.
    """
    train, test = ft.chronological_split(data)
    if train.empty or test.empty:
        raise ValueError("Empty train or test set: check the data period and the split dates.")
    X_train, y_train = train[ft.FEATURE_COLUMNS], train[ft.TARGET]
    X_test, y_test = test[ft.FEATURE_COLUMNS], test[ft.TARGET]
    log(f"train: {len(train)} matches, test: {len(test)} matches")

    before = {}
    for name, pipeline in models.candidate_models().items():
        pipeline.fit(X_train, y_train)
        before[name] = _round(ev.evaluate_model(pipeline, X_test, y_test))

    searches = {}
    for name in models.SEARCH_SPACES:
        start = time.perf_counter()
        searches[name] = models.make_search(name, n_iter=n_iter, n_splits=n_splits).fit(X_train, y_train)
        log(f"  {name:20s} CV F1 macro = {searches[name].best_score_:.3f} ({time.perf_counter() - start:.0f} s)")

    cv_scores = {name: float(search.best_score_) for name, search in searches.items()}
    best_name = max(cv_scores, key=cv_scores.get)
    final_model = searches[best_name].best_estimator_
    proba_model = clone(final_model)
    if "class_weight" in proba_model.named_steps["classifier"].get_params():
        proba_model.set_params(classifier__class_weight=None)
    proba_model.fit(X_train, y_train)

    report = {
        "final_model": best_name,
        "selection": "best F1 macro in TimeSeriesSplit cross-validation (train only)",
        "train_period": [str(train["date"].min().date()), str(train["date"].max().date())],
        "test_period": [str(test["date"].min().date()), str(test["date"].max().date())],
        "n_train": len(train),
        "n_test": len(test),
        "n_iter": n_iter,
        "features": ft.FEATURE_COLUMNS,
        "best_params": {
            name: {k.replace("classifier__", ""): (v if isinstance(v, (int, float, str)) or v is None else str(v))
                   for k, v in search.best_params_.items()}
            for name, search in searches.items()
        },
        "cv_f1_macro": {k: round(v, 4) for k, v in cv_scores.items()},
        "test_metrics_before": before,
        "test_metrics_after": {name: _round(ev.evaluate_model(s.best_estimator_, X_test, y_test))
                               for name, s in searches.items()},
        "test_per_class_final": ev.per_class_report(y_test, final_model.predict(X_test)).round(4)
                                  .to_dict(orient="index"),
        "proba_model": {"file": "proba_model.joblib", "description": "same model without class weighting",
                        "test_metrics": _round(ev.evaluate_model(proba_model, X_test, y_test))},
    }
    return final_model, proba_model, report
