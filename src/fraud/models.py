"""Model training, evaluation, and feature-importance utilities.

Each ``train_*`` function accepts raw (imbalanced) training arrays,
applies SMOTE internally, and returns a :class:`ModelResult` with
all key metrics plus the fitted estimator.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from infra.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    """Container for a trained model and its evaluation metrics."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: np.ndarray = field(repr=False)
    estimator: Any = field(repr=False)


def _apply_smote(
    X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Over-sample the minority class with SMOTE.

    Args:
        X: Feature matrix (training split only).
        y: Target vector.

    Returns:
        Resampled ``(X_res, y_res)`` tuple.
    """
    smote = SMOTE(random_state=settings.random_seed)
    X_res, y_res = smote.fit_resample(X, y)
    logger.info(
        "SMOTE: %d → %d samples (class-0: %d, class-1: %d)",
        len(y),
        len(y_res),
        int((y_res == 0).sum()),
        int((y_res == 1).sum()),
    )
    return X_res, y_res


def _evaluate(
    name: str,
    estimator: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    """Score a fitted estimator on the held-out test set.

    Args:
        name: Human-readable model name.
        estimator: Fitted scikit-learn estimator.
        X_test: Test feature matrix.
        y_test: True labels.

    Returns:
        Populated :class:`ModelResult`.
    """
    y_pred = estimator.predict(X_test)
    y_proba = (
        estimator.predict_proba(X_test)[:, 1]
        if hasattr(estimator, "predict_proba")
        else estimator.decision_function(X_test)
    )

    result = ModelResult(
        name=name,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, y_proba),
        confusion=confusion_matrix(y_test, y_pred),
        estimator=estimator,
    )
    logger.info(
        "%s — Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | AUC: %.4f",
        name,
        result.accuracy,
        result.precision,
        result.recall,
        result.f1,
        result.roc_auc,
    )
    return result


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    """Train a Logistic Regression model with SMOTE-resampled data.

    Args:
        X_train: Training features (imbalanced).
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        :class:`ModelResult` with all metrics.
    """
    X_res, y_res = _apply_smote(X_train, y_train)
    model = LogisticRegression(
        max_iter=1000, random_state=settings.random_seed, n_jobs=-1
    )
    model.fit(X_res, y_res)
    return _evaluate("Logistic Regression", model, X_test, y_test)


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    """Train a Random Forest model with SMOTE-resampled data.

    Args:
        X_train: Training features (imbalanced).
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        :class:`ModelResult` with all metrics.
    """
    X_res, y_res = _apply_smote(X_train, y_train)
    model = RandomForestClassifier(
        n_estimators=100, random_state=settings.random_seed, n_jobs=-1
    )
    model.fit(X_res, y_res)
    return _evaluate("Random Forest", model, X_test, y_test)


def train_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    """Train a Gradient Boosting model with SMOTE-resampled data.

    Args:
        X_train: Training features (imbalanced).
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        :class:`ModelResult` with all metrics.
    """
    X_res, y_res = _apply_smote(X_train, y_train)
    model = GradientBoostingClassifier(
        n_estimators=100, random_state=settings.random_seed
    )
    model.fit(X_res, y_res)
    return _evaluate("Gradient Boosting", model, X_test, y_test)


def get_feature_importance(
    result: ModelResult, feature_names: list[str]
) -> pd.DataFrame:
    """Extract feature importances from a tree-based or linear model.

    Args:
        result: A :class:`ModelResult` whose estimator exposes
            ``feature_importances_`` or ``coef_``.
        feature_names: Column names matching the training matrix.

    Returns:
        ``DataFrame`` with columns ``feature`` and ``importance``,
        sorted descending by absolute importance.
    """
    est = result.estimator
    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_
    elif hasattr(est, "coef_"):
        importances = np.abs(est.coef_[0])
    else:
        raise AttributeError(
            f"{result.name} does not expose feature importances."
        )

    df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)
    return df.reset_index(drop=True)


