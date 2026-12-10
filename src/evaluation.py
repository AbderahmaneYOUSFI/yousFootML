"""Model evaluation helpers (step 5)."""
from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

LABELS = ["H", "D", "A"]


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy, macro precision / recall / F1 and weighted F1."""
    kwargs = {"labels": LABELS, "zero_division": 0}
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", **kwargs),
        "recall_macro": recall_score(y_true, y_pred, average="macro", **kwargs),
        "f1_macro": f1_score(y_true, y_pred, average="macro", **kwargs),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", **kwargs),
    }


def evaluate_model(model, X, y) -> dict[str, float]:
    """Classification metrics plus log loss (quality of the H/D/A probabilities) when available."""
    metrics = classification_metrics(y, model.predict(X))
    if hasattr(model, "predict_proba"):
        metrics["log_loss"] = log_loss(y, model.predict_proba(X), labels=list(model.classes_))
    return metrics


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support}, index=LABELS
    )


def confusion_matrix_frame(y_true, y_pred) -> pd.DataFrame:
    """Rows = actual result, columns = predicted result."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return pd.DataFrame(
        cm,
        index=pd.Index(LABELS, name="réel"),
        columns=pd.Index(LABELS, name="prédit"),
    )


def permutation_importances(model, X, y, n_repeats: int = 5, scoring: str = "f1_macro",
                            random_state: int = 42) -> pd.DataFrame:
    """Drop in score when each feature is shuffled (model-agnostic), sorted by decreasing importance."""
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, scoring=scoring, random_state=random_state, n_jobs=-1
    )
    return pd.DataFrame(
        {"importance_mean": result.importances_mean, "importance_std": result.importances_std},
        index=X.columns,
    ).sort_values("importance_mean", ascending=False)
