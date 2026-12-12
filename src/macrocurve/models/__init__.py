"""Transparent forecasting models used by MacroCurve Atlas.

The package deliberately favors small, auditable estimators over opaque model
families.  Every builder returns a fresh scikit-learn compatible estimator so
that it can be fitted independently inside a chronological fold.
"""

from macrocurve.models.baselines import (
    HistoricalMeanRegressor,
    MajorityClassClassifier,
    PersistenceRegressor,
    PreviousActionClassifier,
)
from macrocurve.models.classification import (
    build_gradient_boosting_classifier,
    build_multinomial_logit,
)
from macrocurve.models.regression import (
    SplitConformalRegressor,
    build_elastic_net,
    build_gradient_boosting_regressor,
    build_ridge,
)

__all__ = [
    "HistoricalMeanRegressor",
    "MajorityClassClassifier",
    "PersistenceRegressor",
    "PreviousActionClassifier",
    "SplitConformalRegressor",
    "build_elastic_net",
    "build_gradient_boosting_classifier",
    "build_gradient_boosting_regressor",
    "build_multinomial_logit",
    "build_ridge",
]
