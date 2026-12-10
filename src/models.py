"""Scikit-learn pipelines (steps 4 and 5).

Every model is a ``Pipeline(preprocess -> classifier)``: imputation, scaling and one-hot encoding are
fitted inside the pipeline, hence on the training data only (including inside each
``TimeSeriesSplit`` fold during hyperparameter search).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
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


# --- hyperparameter search (step 5) -------------------------------------------------------------

SEARCH_SCORING = "f1_macro"  # same weight for H, D and A: a model ignoring draws is penalised
BALANCED = [None, "balanced"]

SEARCH_SPACES = {
    "logistic_regression": (
        lambda: LogisticRegression(max_iter=2000),
        # alpha = 1 / C: regularisation strength (C is deprecated since scikit-learn 1.10)
        {"alpha": loguniform(1e-2, 1e3), "class_weight": BALANCED},
    ),
    "decision_tree": (
        lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": randint(3, 16), "min_samples_leaf": randint(10, 300),
         "criterion": ["gini", "entropy"], "class_weight": BALANCED},
    ),
    "random_forest": (
        lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {"n_estimators": randint(150, 401), "max_depth": randint(4, 21), "min_samples_leaf": randint(5, 80),
         "max_features": ["sqrt", 0.3, 0.5], "class_weight": BALANCED + ["balanced_subsample"]},
    ),
    # HistGradientBoosting: same gradient boosting algorithm, binned features -> 10-50x faster to search
    "gradient_boosting": (
        lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {"learning_rate": loguniform(0.02, 0.3), "max_iter": randint(100, 501),
         "max_leaf_nodes": randint(8, 64), "min_samples_leaf": randint(20, 300),
         "l2_regularization": uniform(0, 1), "class_weight": BALANCED},
    ),
}


def make_search(name: str, n_iter: int = 20, n_splits: int = 5) -> RandomizedSearchCV:
    """Randomized search over ``SEARCH_SPACES[name]`` with chronological cross-validation.

    The training data must be sorted by date: ``TimeSeriesSplit`` always validates on matches that
    come after the ones it trains on (never a shuffled KFold).
    """
    make_classifier, space = SEARCH_SPACES[name]
    distributions = {f"classifier__{param}": values for param, values in space.items()}
    return RandomizedSearchCV(
        make_pipeline(make_classifier()),
        distributions,
        n_iter=n_iter,
        scoring=SEARCH_SCORING,
        cv=TimeSeriesSplit(n_splits=n_splits),
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
