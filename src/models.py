"""Scikit-learn pipelines (steps 4 and 5).

Every model is a ``Pipeline(preprocess -> classifier)``: imputation, scaling and one-hot encoding are
fitted inside the pipeline, hence on the training data only (including inside each
``TimeSeriesSplit`` fold during hyperparameter search).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        # missing values = team without enough history (first matches); median of the training set
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def make_pipeline(classifier) -> Pipeline:
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])


def candidate_models() -> dict[str, Pipeline]:
    """Default configuration of each algorithm (before optimisation), plus a naive baseline."""
    return {
        "baseline_most_frequent": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "logistic_regression": make_pipeline(LogisticRegression(max_iter=1000)),
        "decision_tree": make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "random_forest": make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        "gradient_boosting": make_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE)),
    }
