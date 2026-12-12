"""Probability calibration diagnostics and validation-only calibration."""

from __future__ import annotations

from collections.abc import Iterable
from inspect import signature
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


def _validate_probabilities(probabilities: Any) -> np.ndarray:
    proba = np.asarray(probabilities, dtype=float)
    if proba.ndim != 2:
        raise ValueError("probabilities must be a two-dimensional matrix")
    if np.any(~np.isfinite(proba)) or np.any(proba < 0):
        raise ValueError("probabilities must be finite and non-negative")
    row_sum = proba.sum(axis=1)
    if np.any(row_sum <= 0):
        raise ValueError("each probability row must have positive mass")
    return proba / row_sum[:, None]


def reliability_table(
    y_true: Iterable[Any],
    probabilities: Any,
    *,
    labels: Iterable[Any],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return top-label reliability bins for a multiclass classifier."""

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    labels_array = np.asarray(list(labels))
    proba = _validate_probabilities(probabilities)
    if proba.shape[1] != labels_array.size:
        raise ValueError("probability columns must match labels")
    target = np.asarray(list(y_true))
    if len(target) != proba.shape[0]:
        raise ValueError("y_true and probabilities must have equal row counts")
    predicted_index = np.argmax(proba, axis=1)
    confidence = np.max(proba, axis=1)
    correct = labels_array[predicted_index] == target
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.minimum(np.searchsorted(edges, confidence, side="right") - 1, n_bins - 1)
    bin_id = np.maximum(bin_id, 0)
    rows: list[dict[str, float | int]] = []
    for index in range(n_bins):
        mask = bin_id == index
        count = int(mask.sum())
        rows.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_confidence": float(np.mean(confidence[mask])) if count else np.nan,
                "observed_accuracy": float(np.mean(correct[mask])) if count else np.nan,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: Iterable[Any],
    probabilities: Any,
    *,
    labels: Iterable[Any],
    n_bins: int = 10,
) -> float:
    """Compute frequency-weighted top-label expected calibration error."""

    table = reliability_table(y_true, probabilities, labels=labels, n_bins=n_bins)
    populated = table[table["count"] > 0]
    if populated.empty:
        return float("nan")
    weights = populated["count"] / populated["count"].sum()
    gap = (populated["mean_confidence"] - populated["observed_accuracy"]).abs()
    return float((weights * gap).sum())


class ValidationCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Calibrate a fitted classifier on an earlier validation window.

    Calibration is one-vs-rest and never refits the underlying estimator.
    Sigmoid calibration is the default for small monetary-policy samples;
    isotonic calibration is available when the validation window is larger.
    """

    def __init__(self, fitted_estimator: Any, method: str = "sigmoid") -> None:
        if method not in {"sigmoid", "isotonic"}:
            raise ValueError("method must be 'sigmoid' or 'isotonic'")
        self.fitted_estimator = fitted_estimator
        self.method = method

    def fit(self, X_validation: Any, y_validation: Iterable[Any]) -> ValidationCalibratedClassifier:
        if not hasattr(self.fitted_estimator, "classes_"):
            raise ValueError("fitted_estimator must already be fitted")
        raw = _validate_probabilities(self.fitted_estimator.predict_proba(X_validation))
        target = np.asarray(list(y_validation))
        if len(target) != raw.shape[0]:
            raise ValueError("Validation features and targets have different lengths")
        self.classes_ = np.asarray(self.fitted_estimator.classes_)
        self.calibrators_: list[Any | None] = []
        self.constant_outputs_: list[float | None] = []
        for class_index, class_label in enumerate(self.classes_):
            binary = (target == class_label).astype(int)
            if np.unique(binary).size < 2:
                self.calibrators_.append(None)
                self.constant_outputs_.append(float(binary[0]) if binary.size else 0.0)
                continue
            if self.method == "sigmoid":
                options: dict[str, Any] = {"solver": "lbfgs"}
                if "alpha" in signature(LogisticRegression).parameters:
                    options["alpha"] = 0.001
                else:  # scikit-learn < 1.10
                    options["C"] = 1_000.0
                calibrator: Any = LogisticRegression(**options)
                calibrator.fit(raw[:, [class_index]], binary)
            else:
                calibrator = IsotonicRegression(out_of_bounds="clip")
                calibrator.fit(raw[:, class_index], binary)
            self.calibrators_.append(calibrator)
            self.constant_outputs_.append(None)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("classes_", "calibrators_"))
        raw = _validate_probabilities(self.fitted_estimator.predict_proba(X))
        result = np.empty_like(raw)
        for index, calibrator in enumerate(self.calibrators_):
            if calibrator is None:
                result[:, index] = float(self.constant_outputs_[index])
            elif self.method == "sigmoid":
                result[:, index] = calibrator.predict_proba(raw[:, [index]])[:, 1]
            else:
                result[:, index] = calibrator.predict(raw[:, index])
        # One-vs-rest outputs need not sum to one.  If every output is zero,
        # retain the original distribution rather than fabricating a uniform one.
        row_sum = result.sum(axis=1)
        zero = row_sum <= 0
        result[zero] = raw[zero]
        return result / result.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
