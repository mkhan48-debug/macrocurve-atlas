"""Builders for policy-direction classifiers."""

from __future__ import annotations

from inspect import signature

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_multinomial_logit(
    *,
    regularization_strength: float = 1.0,
    class_weight: str | dict[str, float] | None = "balanced",
    max_iter: int = 2_000,
    random_state: int = 42,
) -> Pipeline:
    """Return an imputation/scaling/regularized-logit pipeline.

    Keeping imputation and scaling inside the estimator is essential: during
    walk-forward evaluation their statistics are learned from each training
    fold only, never from the full dataset.
    """

    if regularization_strength <= 0:
        raise ValueError("regularization_strength must be positive")
    logistic_options = {
        "class_weight": class_weight,
        "max_iter": max_iter,
        "random_state": random_state,
        "solver": "lbfgs",
    }
    if "alpha" in signature(LogisticRegression).parameters:
        logistic_options["alpha"] = 1.0 / regularization_strength
    else:  # scikit-learn < 1.10
        logistic_options["C"] = regularization_strength
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(**logistic_options),
            ),
        ]
    )


def build_gradient_boosting_classifier(
    *,
    learning_rate: float = 0.05,
    max_iter: int = 200,
    max_leaf_nodes: int = 15,
    min_samples_leaf: int = 12,
    l2_regularization: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Return a conservative nonlinear challenger model.

    The model is intentionally small.  It is a challenger to the transparent
    logistic model, not an automatic replacement for it.
    """

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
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
