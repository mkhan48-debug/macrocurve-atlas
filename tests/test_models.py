from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macrocurve.models import (
    MajorityClassClassifier,
    PersistenceRegressor,
    PreviousActionClassifier,
    SplitConformalRegressor,
    build_multinomial_logit,
    build_ridge,
)


def test_majority_baseline_exposes_empirical_probabilities() -> None:
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    model = MajorityClassClassifier().fit(X, ["hold", "hold", "hike", "hold"])

    assert model.predict(X.iloc[:2]).tolist() == ["hold", "hold"]
    class_probability = dict(zip(model.classes_, model.predict_proba(X.iloc[:1])[0], strict=True))
    assert class_probability == pytest.approx({"hike": 0.25, "hold": 0.75})


def test_previous_action_uses_latest_training_target() -> None:
    X = np.arange(6).reshape(-1, 1)
    model = PreviousActionClassifier().fit(X, ["hold", "hike", "hold", "cut", "cut", "hike"])

    assert model.predict(X[:3]).tolist() == ["hike", "hike", "hike"]


def test_transparent_models_fit_missing_numeric_features() -> None:
    X = pd.DataFrame(
        {
            "slope": [-1.0, -0.8, np.nan, 0.1, 0.2, 0.8, 1.0, 1.2, -0.4],
            "inflation": [1.0, 1.2, 1.4, 2.0, np.nan, 3.0, 3.3, 3.8, 1.7],
        }
    )
    classes = np.array(["cut", "cut", "cut", "hold", "hold", "hike", "hike", "hike", "hold"])
    classifier = build_multinomial_logit(regularization_strength=0.5).fit(X, classes)
    regressor = build_ridge(alpha=2.0).fit(X, np.linspace(-0.2, 0.2, len(X)))

    assert classifier.predict_proba(X).shape == (len(X), 3)
    assert np.allclose(classifier.predict_proba(X).sum(axis=1), 1.0)
    assert np.isfinite(regressor.predict(X)).all()


def test_split_conformal_uses_held_out_residuals() -> None:
    X_train = np.arange(20, dtype=float).reshape(-1, 1)
    y_train = 2.0 * X_train[:, 0]
    X_cal = np.arange(20, 25, dtype=float).reshape(-1, 1)
    y_cal = 2.0 * X_cal[:, 0] + np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    model = SplitConformalRegressor(build_ridge(alpha=0.0), alpha=0.20).fit(
        X_train,
        y_train,
        X_calibration=X_cal,
        y_calibration=y_cal,
    )

    point, lower, upper = model.predict_interval(np.array([[30.0]]))
    assert point.shape == lower.shape == upper.shape == (1,)
    assert model.n_calibration_ == 5
    assert model.interval_radius_ >= 1.0
    assert lower[0] <= point[0] <= upper[0]


def test_persistence_regressor_predicts_no_change() -> None:
    X = np.ones((4, 2))
    model = PersistenceRegressor().fit(X, [0.1, -0.1, 0.2, 0.0])
    assert model.predict(X).tolist() == [0.0, 0.0, 0.0, 0.0]
