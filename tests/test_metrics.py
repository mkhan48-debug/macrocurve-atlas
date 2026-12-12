from __future__ import annotations

import numpy as np
import pytest

from macrocurve.evaluation import (
    classification_metrics,
    expected_calibration_error,
    multiclass_brier_score,
    regression_metrics,
    reliability_table,
)

LABELS = ["cut", "hold", "hike"]


def test_perfect_multiclass_predictions_have_zero_proper_score_loss() -> None:
    y = np.array(LABELS)
    probabilities = np.eye(3)
    metrics = classification_metrics(y, y, probabilities, labels=LABELS, n_calibration_bins=5)

    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["log_loss"] == pytest.approx(0.0)
    assert metrics["brier"] == pytest.approx(0.0)
    assert metrics["expected_calibration_error"] == pytest.approx(0.0)


def test_multiclass_brier_rejects_unscaled_scores() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        multiclass_brier_score(["hold"], [[0.2, 0.2, 0.2]], labels=LABELS)


def test_reliability_table_accounts_for_every_observation() -> None:
    probabilities = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.2, 0.6],
            [0.1, 0.7, 0.2],
        ]
    )
    y = ["cut", "hike", "hike", "hold"]
    table = reliability_table(y, probabilities, labels=LABELS, n_bins=4)

    assert table["count"].sum() == 4
    assert 0.0 <= expected_calibration_error(y, probabilities, labels=LABELS, n_bins=4) <= 1.0


def test_regression_metrics_convert_percentage_points_to_basis_points() -> None:
    metrics = regression_metrics(
        [0.10, -0.20],
        [0.05, -0.10],
        lower=[0.00, -0.25],
        upper=[0.15, -0.05],
    )

    assert metrics["mae_bp"] == pytest.approx(7.5)
    assert metrics["directional_accuracy"] == pytest.approx(1.0)
    assert metrics["interval_coverage"] == pytest.approx(1.0)
    assert metrics["average_interval_width_bp"] == pytest.approx(17.5)
