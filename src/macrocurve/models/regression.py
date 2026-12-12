"""Builders and uncertainty wrappers for yield-change regressions."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def build_ridge(*, alpha: float = 10.0) -> Pipeline:
    """Return a leakage-safe ridge-regression pipeline."""

    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def build_elastic_net(
    *,
    alpha: float = 0.01,
    l1_ratio: float = 0.25,
    max_iter: int = 10_000,
    random_state: int = 42,
) -> Pipeline:
    """Return a standardized elastic-net pipeline."""

    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if not 0 <= l1_ratio <= 1:
        raise ValueError("l1_ratio must lie in [0, 1]")
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                ElasticNet(
                    alpha=alpha,
                    l1_ratio=l1_ratio,
                    max_iter=max_iter,
                    random_state=random_state,
                    selection="cyclic",
                ),
            ),
        ]
    )


def build_gradient_boosting_regressor(
    *,
    learning_rate: float = 0.05,
    max_iter: int = 200,
    max_leaf_nodes: int = 15,
    min_samples_leaf: int = 12,
    l2_regularization: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Return a regularized nonlinear challenger for yield changes."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingRegressor(
                    learning_rate=learning_rate,
                    max_iter=max_iter,
                    max_leaf_nodes=max_leaf_nodes,
                    min_samples_leaf=min_samples_leaf,
                    l2_regularization=l2_regularization,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _finite_sample_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Conservative split-conformal residual quantile.

    The ``higher`` rule implements the standard finite-sample conformal rank
    ``ceil((n + 1) * (1 - alpha))`` without interpolating between residuals.
    """

    if residuals.size == 0:
        raise ValueError("At least one calibration residual is required")
    rank = int(np.ceil((residuals.size + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), residuals.size)
    return float(np.partition(residuals, rank - 1)[rank - 1])


class SplitConformalRegressor(RegressorMixin, BaseEstimator):
    """Wrap a point estimator with validation-only prediction intervals.

    ``fit`` deliberately requires a distinct calibration set.  This makes it
    harder to accidentally estimate interval width on the same observations
    used for model fitting or on the eventual test period.
    """

    def __init__(self, estimator: Any, alpha: float = 0.20) -> None:
        self.estimator = estimator
        self.alpha = alpha

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        X_calibration: Any,
        y_calibration: Any,
    ) -> SplitConformalRegressor:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if len(y_calibration) == 0:
            raise ValueError("Calibration set cannot be empty")
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        calibration_prediction = np.asarray(self.estimator_.predict(X_calibration), dtype=float)
        residuals = np.abs(np.asarray(y_calibration, dtype=float) - calibration_prediction)
        self.interval_radius_ = _finite_sample_quantile(residuals, self.alpha)
        self.n_calibration_ = int(residuals.size)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("estimator_", "interval_radius_"))
        return np.asarray(self.estimator_.predict(X), dtype=float)

    def predict_interval(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return point predictions and symmetric lower/upper bounds."""

        point = self.predict(X)
        return point, point - self.interval_radius_, point + self.interval_radius_
