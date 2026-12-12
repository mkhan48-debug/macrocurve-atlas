"""Metrics chosen for imbalanced policy classes and yield forecasts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
)

from macrocurve.evaluation.calibration import expected_calibration_error


def multiclass_brier_score(
    y_true: Iterable[Any], probabilities: Any, *, labels: Iterable[Any]
) -> float:
    """Return the multiclass Brier score (range 0 to 2)."""

    target = np.asarray(list(y_true))
    proba = np.asarray(probabilities, dtype=float)
    label_array = np.asarray(list(labels))
    if proba.shape != (len(target), len(label_array)):
        raise ValueError("probability matrix has the wrong shape")
    if np.any(proba < 0) or not np.allclose(proba.sum(axis=1), 1.0, atol=1e-7):
        raise ValueError("each probability row must be non-negative and sum to one")
    label_to_index = {label: index for index, label in enumerate(label_array)}
    try:
        encoded = np.asarray([label_to_index[value] for value in target])
    except KeyError as error:
        raise ValueError(f"Unknown target label: {error.args[0]!r}") from error
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(len(target)), encoded] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def classification_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    probabilities: Any,
    *,
    labels: Iterable[Any],
    n_calibration_bins: int = 10,
) -> dict[str, Any]:
    """Compute the project's complete policy-classification scorecard."""

    true = np.asarray(list(y_true))
    predicted = np.asarray(list(y_pred))
    label_array = np.asarray(list(labels))
    proba = np.asarray(probabilities, dtype=float)
    if len(true) == 0:
        raise ValueError("Cannot evaluate an empty prediction set")
    label_to_index = {label: index for index, label in enumerate(label_array)}
    try:
        encoded = np.asarray([label_to_index[value] for value in true], dtype=int)
    except KeyError as error:
        raise ValueError(f"Unknown target label: {error.args[0]!r}") from error
    if proba.shape != (len(true), len(label_array)):
        raise ValueError("probability matrix has the wrong shape")
    # scikit-learn's log_loss sorts string labels internally in some versions,
    # which can silently mismatch an explicit economic order such as
    # cut/hold/hike.  Indexing directly preserves the caller's column order.
    clipped_probability = np.clip(proba[np.arange(len(true)), encoded], 1e-15, 1.0)
    multiclass_log_loss = float(-np.mean(np.log(clipped_probability)))
    per_class = recall_score(
        true,
        predicted,
        labels=label_array,
        average=None,
        zero_division=0,
    )
    return {
        "balanced_accuracy": float(balanced_accuracy_score(true, predicted)),
        "macro_f1": float(
            f1_score(true, predicted, labels=label_array, average="macro", zero_division=0)
        ),
        "log_loss": multiclass_log_loss,
        "brier": multiclass_brier_score(true, proba, labels=label_array),
        "expected_calibration_error": expected_calibration_error(
            true,
            proba,
            labels=label_array,
            n_bins=n_calibration_bins,
        ),
        "per_class_recall": {
            str(label): float(score) for label, score in zip(label_array, per_class, strict=True)
        },
        "confusion_matrix": confusion_matrix(true, predicted, labels=label_array).tolist(),
        "labels": [str(label) for label in label_array],
        "n_observations": int(len(true)),
    }


def regression_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    *,
    lower: Iterable[float] | None = None,
    upper: Iterable[float] | None = None,
    value_to_basis_points: float = 100.0,
) -> dict[str, float | int]:
    """Compute yield-change metrics, reporting errors in basis points.

    Treasury yields are conventionally stored in percentage points, where a
    0.01 move is one basis point.  Therefore the default multiplier is 100.
    Pass ``1`` if the supplied values are already in basis points.
    """

    true = np.asarray(list(y_true), dtype=float)
    predicted = np.asarray(list(y_pred), dtype=float)
    if true.shape != predicted.shape or true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and have equal shape")
    error_scale = float(value_to_basis_points)
    metrics: dict[str, float | int] = {
        "mae_bp": float(mean_absolute_error(true, predicted) * error_scale),
        "rmse_bp": float(np.sqrt(mean_squared_error(true, predicted)) * error_scale),
        "directional_accuracy": float(np.mean(np.sign(true) == np.sign(predicted))),
        "n_observations": int(true.size),
    }
    if (lower is None) != (upper is None):
        raise ValueError("lower and upper intervals must be supplied together")
    if lower is not None and upper is not None:
        low = np.asarray(list(lower), dtype=float)
        high = np.asarray(list(upper), dtype=float)
        if low.shape != true.shape or high.shape != true.shape:
            raise ValueError("interval arrays must match y_true")
        if np.any(low > high):
            raise ValueError("interval lower bounds cannot exceed upper bounds")
        metrics["interval_coverage"] = float(np.mean((true >= low) & (true <= high)))
        metrics["average_interval_width_bp"] = float(np.mean(high - low) * error_scale)
    return metrics
