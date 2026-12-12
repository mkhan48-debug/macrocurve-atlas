"""Simple baselines that every more complicated model must beat."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted


def _row_count(X: Any) -> int:
    """Return the number of rows without coercing a sparse frame to an array."""

    if not hasattr(X, "shape") or len(X.shape) == 0:
        raise ValueError("X must be a two-dimensional, array-like object")
    return int(X.shape[0])


class MajorityClassClassifier(ClassifierMixin, BaseEstimator):
    """Predict the most frequent class observed in the training fold.

    ``predict_proba`` returns empirical training frequencies.  This makes the
    baseline useful for log-loss and Brier-score comparisons as well as top-
    class accuracy comparisons.
    """

    def fit(self, X: Any, y: Any) -> MajorityClassClassifier:
        labels, counts = np.unique(np.asarray(y), return_counts=True)
        if labels.size == 0:
            raise ValueError("Cannot fit a classifier with no targets")
        self.classes_ = labels
        self.class_prior_ = counts.astype(float) / counts.sum()
        self.majority_class_ = labels[int(np.argmax(counts))]
        self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) > 1 else 0
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("classes_", "majority_class_"))
        return np.repeat(self.majority_class_, _row_count(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("classes_", "class_prior_"))
        return np.tile(self.class_prior_, (_row_count(X), 1))


class PreviousActionClassifier(ClassifierMixin, BaseEstimator):
    """Use the chronologically latest observed action as the next prediction.

    The walk-forward evaluator sorts each training fold before calling ``fit``.
    When used independently, callers should likewise pass ``y`` in temporal
    order.  Probabilities are one-hot by design: this is a deliberately strong
    but poorly calibrated persistence benchmark.
    """

    def fit(self, X: Any, y: Any) -> PreviousActionClassifier:
        target = np.asarray(y)
        if target.size == 0:
            raise ValueError("Cannot fit a classifier with no targets")
        self.classes_ = np.unique(target)
        self.last_action_ = target[-1]
        self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) > 1 else 0
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("classes_", "last_action_"))
        return np.repeat(self.last_action_, _row_count(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("classes_", "last_action_"))
        result = np.zeros((_row_count(X), len(self.classes_)), dtype=float)
        index = int(np.flatnonzero(self.classes_ == self.last_action_)[0])
        result[:, index] = 1.0
        return result


class PersistenceRegressor(RegressorMixin, BaseEstimator):
    """Predict no change for a change-in-yield target."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def fit(self, X: Any, y: Any) -> PersistenceRegressor:
        if len(y) == 0:
            raise ValueError("Cannot fit a regressor with no targets")
        self.constant_ = float(self.value)
        self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) > 1 else 0
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "constant_")
        return np.full(_row_count(X), self.constant_, dtype=float)


class HistoricalMeanRegressor(RegressorMixin, BaseEstimator):
    """Predict the mean target available within the current training fold."""

    def fit(self, X: Any, y: Any) -> HistoricalMeanRegressor:
        target = np.asarray(y, dtype=float)
        if target.size == 0:
            raise ValueError("Cannot fit a regressor with no targets")
        self.mean_ = float(np.mean(target))
        self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) > 1 else 0
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "mean_")
        return np.full(_row_count(X), self.mean_, dtype=float)
