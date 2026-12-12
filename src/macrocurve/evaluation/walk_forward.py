"""Strict expanding-window, point-in-time model evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone

from macrocurve.evaluation.calibration import ValidationCalibratedClassifier
from macrocurve.models.baselines import MajorityClassClassifier
from macrocurve.models.regression import SplitConformalRegressor

EstimatorSource = Any | Callable[[], Any]


@dataclass(frozen=True)
class WalkForwardResult:
    """Predictions plus a fold-level audit trail."""

    predictions: pd.DataFrame
    folds: pd.DataFrame
    task: Literal["classification", "regression"]
    feature_columns: tuple[str, ...]


def _new_estimator(source: EstimatorSource) -> Any:
    estimator = source() if callable(source) and not hasattr(source, "fit") else clone(source)
    if not hasattr(estimator, "fit") or not hasattr(estimator, "predict"):
        raise TypeError("estimator must be an estimator or a zero-argument factory")
    return estimator


def _prepare(
    data: pd.DataFrame,
    *,
    date_col: str,
    target_col: str,
    feature_cols: Sequence[str],
    outcome_available_col: str | None,
) -> pd.DataFrame:
    required = {date_col, target_col, *feature_cols}
    if outcome_available_col:
        required.add(outcome_available_col)
    missing = required - set(data.columns)
    if missing:
        raise KeyError(f"Walk-forward columns not found: {sorted(missing)}")
    frame = data.loc[
        :,
        list(
            dict.fromkeys(
                [date_col, target_col, *feature_cols]
                + ([outcome_available_col] if outcome_available_col else [])
            )
        ),
    ].copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="raise")
    if outcome_available_col:
        frame[outcome_available_col] = pd.to_datetime(frame[outcome_available_col], errors="raise")
    frame = (
        frame.dropna(subset=[date_col, target_col])
        .sort_values(date_col, kind="stable")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError("No usable observations remain after dropping missing dates/targets")
    return frame


def _training_fold(
    frame: pd.DataFrame,
    *,
    date_col: str,
    test_date: pd.Timestamp,
    gap: int,
    outcome_available_col: str | None,
) -> pd.DataFrame:
    training = frame[frame[date_col] < test_date]
    if outcome_available_col:
        training = training[training[outcome_available_col] < test_date]
    if gap:
        unique_dates = training[date_col].drop_duplicates().sort_values()
        if len(unique_dates) <= gap:
            return training.iloc[0:0]
        training = training[training[date_col] <= unique_dates.iloc[-gap - 1]]
    return training


def _global_class_order(target: Iterable[Any], classes: Sequence[Any] | None) -> np.ndarray:
    if classes is not None:
        labels = np.asarray(list(classes))
    else:
        observed = list(pd.unique(pd.Series(list(target))))
        canonical = [label for label in ("cut", "hold", "hike") if label in observed]
        extras = sorted((label for label in observed if label not in canonical), key=str)
        labels = np.asarray(canonical + extras)
    if labels.size < 2 or len(set(labels.tolist())) != labels.size:
        raise ValueError("At least two distinct, non-duplicated class labels are required")
    return labels


def _aligned_probabilities(model: Any, X: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise TypeError("Classification estimators must expose predict_proba and classes_")
    raw = np.asarray(model.predict_proba(X), dtype=float)
    result = np.zeros((len(X), len(labels)), dtype=float)
    label_index = {label: index for index, label in enumerate(labels)}
    for source_index, label in enumerate(np.asarray(model.classes_)):
        if label not in label_index:
            raise ValueError(f"Estimator emitted unexpected class {label!r}")
        result[:, label_index[label]] = raw[:, source_index]
    row_sum = result.sum(axis=1)
    if np.any(row_sum <= 0):
        raise ValueError("Estimator returned a zero-probability row")
    return result / row_sum[:, None]


def walk_forward_classification(
    data: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str = "target_action_class",
    date_col: str = "decision_date",
    estimator: EstimatorSource,
    min_train_size: int = 40,
    step: int = 1,
    gap: int = 0,
    outcome_available_col: str | None = None,
    classes: Sequence[Any] | None = None,
    calibration_size: int = 0,
    calibration_method: str = "sigmoid",
) -> WalkForwardResult:
    """Generate expanding-window policy probabilities without time leakage.

    If supplied, ``outcome_available_col`` prevents a target from entering the
    training set until its outcome was actually observable.  Calibration uses
    the chronological tail of each training fold and never the test row.
    """

    if min_train_size < 2 or step < 1 or gap < 0 or calibration_size < 0:
        raise ValueError("Invalid walk-forward window parameters")
    frame = _prepare(
        data,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        outcome_available_col=outcome_available_col,
    )
    labels = _global_class_order(frame[target_col], classes)
    test_dates = frame[date_col].drop_duplicates().sort_values().tolist()
    prediction_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    eligible_index = 0
    for test_date_value in test_dates:
        test_date = pd.Timestamp(test_date_value)
        training = _training_fold(
            frame,
            date_col=date_col,
            test_date=test_date,
            gap=gap,
            outcome_available_col=outcome_available_col,
        )
        if len(training) < min_train_size:
            continue
        if eligible_index % step:
            eligible_index += 1
            continue
        eligible_index += 1
        test = frame[frame[date_col] == test_date]
        fallback_reason: str | None = None
        calibrated = False
        validation_count = 0
        if training[target_col].nunique() < 2:
            model: Any = MajorityClassClassifier().fit(
                training[list(feature_cols)], training[target_col]
            )
            fallback_reason = "training fold contained one class"
        else:
            model = _new_estimator(estimator)
            if calibration_size and len(training) - calibration_size >= 2:
                base = training.iloc[:-calibration_size]
                validation = training.iloc[-calibration_size:]
                if base[target_col].nunique() >= 2:
                    model.fit(base[list(feature_cols)], base[target_col])
                    model = ValidationCalibratedClassifier(model, method=calibration_method).fit(
                        validation[list(feature_cols)], validation[target_col]
                    )
                    calibrated = True
                    validation_count = len(validation)
                else:
                    model.fit(training[list(feature_cols)], training[target_col])
                    fallback_reason = "calibration skipped: base fold contained one class"
            else:
                model.fit(training[list(feature_cols)], training[target_col])
        probabilities = _aligned_probabilities(model, test[list(feature_cols)], labels)
        predictions = labels[np.argmax(probabilities, axis=1)]
        for row_index, (_, row) in enumerate(test.iterrows()):
            output: dict[str, Any] = {
                date_col: test_date,
                "actual": row[target_col],
                "prediction": predictions[row_index],
            }
            output.update(
                {
                    f"prob_{label}": probabilities[row_index, index]
                    for index, label in enumerate(labels)
                }
            )
            prediction_rows.append(output)
        fold_rows.append(
            {
                "forecast_date": test_date,
                "train_start": training[date_col].min(),
                "train_end": training[date_col].max(),
                "n_train": len(training),
                "n_validation": validation_count,
                "n_test": len(test),
                "calibrated": calibrated,
                "model_name": type(model).__name__,
                "fallback_reason": fallback_reason,
            }
        )
    if not prediction_rows:
        raise ValueError("No walk-forward folds were eligible; lower min_train_size or add data")
    return WalkForwardResult(
        predictions=pd.DataFrame(prediction_rows),
        folds=pd.DataFrame(fold_rows),
        task="classification",
        feature_columns=tuple(feature_cols),
    )


def walk_forward_regression(
    data: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str,
    date_col: str = "date",
    estimator: EstimatorSource,
    min_train_size: int = 100,
    step: int = 1,
    gap: int = 0,
    outcome_available_col: str | None = None,
    calibration_size: int = 0,
    interval_alpha: float = 0.20,
) -> WalkForwardResult:
    """Generate expanding-window yield-change forecasts and optional intervals."""

    if min_train_size < 2 or step < 1 or gap < 0 or calibration_size < 0:
        raise ValueError("Invalid walk-forward window parameters")
    if not 0 < interval_alpha < 1:
        raise ValueError("interval_alpha must lie strictly between 0 and 1")
    frame = _prepare(
        data,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        outcome_available_col=outcome_available_col,
    )
    prediction_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    test_dates = frame[date_col].drop_duplicates().sort_values().tolist()
    eligible_index = 0
    for test_date_value in test_dates:
        test_date = pd.Timestamp(test_date_value)
        training = _training_fold(
            frame,
            date_col=date_col,
            test_date=test_date,
            gap=gap,
            outcome_available_col=outcome_available_col,
        )
        if len(training) < min_train_size:
            continue
        if eligible_index % step:
            eligible_index += 1
            continue
        eligible_index += 1
        test = frame[frame[date_col] == test_date]
        base_model = _new_estimator(estimator)
        lower: np.ndarray | None = None
        upper: np.ndarray | None = None
        validation_count = 0
        if calibration_size and len(training) - calibration_size >= 2:
            base = training.iloc[:-calibration_size]
            validation = training.iloc[-calibration_size:]
            model: Any = SplitConformalRegressor(base_model, alpha=interval_alpha).fit(
                base[list(feature_cols)],
                base[target_col],
                X_calibration=validation[list(feature_cols)],
                y_calibration=validation[target_col],
            )
            point, lower, upper = model.predict_interval(test[list(feature_cols)])
            validation_count = len(validation)
        else:
            model = base_model.fit(training[list(feature_cols)], training[target_col])
            point = np.asarray(model.predict(test[list(feature_cols)]), dtype=float)
        for row_index, (_, row) in enumerate(test.iterrows()):
            output: dict[str, Any] = {
                date_col: test_date,
                "actual": float(row[target_col]),
                "prediction": float(point[row_index]),
            }
            if lower is not None and upper is not None:
                output["lower"] = float(lower[row_index])
                output["upper"] = float(upper[row_index])
            prediction_rows.append(output)
        fold_rows.append(
            {
                "forecast_date": test_date,
                "train_start": training[date_col].min(),
                "train_end": training[date_col].max(),
                "n_train": len(training),
                "n_validation": validation_count,
                "n_test": len(test),
                "model_name": type(model).__name__,
            }
        )
    if not prediction_rows:
        raise ValueError("No walk-forward folds were eligible; lower min_train_size or add data")
    return WalkForwardResult(
        predictions=pd.DataFrame(prediction_rows),
        folds=pd.DataFrame(fold_rows),
        task="regression",
        feature_columns=tuple(feature_cols),
    )
