from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macrocurve.evaluation.walk_forward import (
    walk_forward_classification,
    walk_forward_regression,
)
from macrocurve.models import MajorityClassClassifier, PersistenceRegressor, build_ridge


def _classification_frame() -> pd.DataFrame:
    dates = pd.date_range("2010-01-01", periods=18, freq="90D")
    return pd.DataFrame(
        {
            "decision_date": dates,
            "x": np.linspace(-2.0, 2.0, len(dates)),
            "target_action_class": ["cut", "hold", "hike"] * 6,
        }
    )


def test_classification_walk_forward_is_strictly_chronological() -> None:
    result = walk_forward_classification(
        _classification_frame(),
        feature_cols=["x"],
        estimator=MajorityClassClassifier(),
        min_train_size=6,
        classes=["cut", "hold", "hike"],
    )

    assert (result.folds["train_end"] < result.folds["forecast_date"]).all()
    assert len(result.predictions) == 12
    probability_columns = ["prob_cut", "prob_hold", "prob_hike"]
    assert np.allclose(result.predictions[probability_columns].sum(axis=1), 1.0)


def test_outcome_availability_blocks_unobserved_targets() -> None:
    frame = _classification_frame()
    frame["outcome_available"] = frame["decision_date"] + pd.Timedelta(days=200)
    result = walk_forward_classification(
        frame,
        feature_cols=["x"],
        estimator=MajorityClassClassifier(),
        min_train_size=3,
        outcome_available_col="outcome_available",
        classes=["cut", "hold", "hike"],
    )

    assert (result.folds["train_end"] < result.folds["forecast_date"]).all()
    # Two recent meeting outcomes are unavailable at most forecast timestamps.
    first_forecast = result.folds.iloc[0]
    assert first_forecast["n_train"] == 3
    assert first_forecast["forecast_date"] == frame.loc[5, "decision_date"]


def test_regression_walk_forward_generates_validation_only_intervals() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2018-01-01", periods=30, freq="B")
    frame = pd.DataFrame(
        {
            "date": dates,
            "momentum": rng.normal(size=len(dates)),
        }
    )
    frame["target_10y_5d"] = 0.05 * frame["momentum"] + rng.normal(0, 0.01, len(frame))
    result = walk_forward_regression(
        frame,
        feature_cols=["momentum"],
        target_col="target_10y_5d",
        estimator=build_ridge(alpha=1.0),
        min_train_size=15,
        calibration_size=5,
        interval_alpha=0.20,
    )

    assert {"lower", "upper"}.issubset(result.predictions.columns)
    assert (result.predictions["lower"] <= result.predictions["prediction"]).all()
    assert (result.predictions["prediction"] <= result.predictions["upper"]).all()
    assert (result.folds["train_end"] < result.folds["forecast_date"]).all()
    assert (result.folds["n_validation"] == 5).all()


def test_walk_forward_rejects_insufficient_history() -> None:
    with pytest.raises(ValueError, match="No walk-forward folds"):
        walk_forward_regression(
            pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=5),
                    "x": range(5),
                    "target": range(5),
                }
            ),
            feature_cols=["x"],
            target_col="target",
            estimator=PersistenceRegressor(),
            min_train_size=10,
        )
