from __future__ import annotations

import pandas as pd
import pytest

from macrocurve.data.schemas import validate_macro_observations
from macrocurve.vintage.point_in_time import (
    LeakageError,
    asof_macro_snapshot,
    assert_snapshot_is_point_in_time,
    assert_training_precedes_forecast,
)


def _current_only_row() -> pd.DataFrame:
    return validate_macro_observations(
        pd.DataFrame(
            [
                {
                    "series_id": "BLS_CURRENT",
                    "observation_date": "2019-01-01",
                    "reference_period": "2019-01-01",
                    # A current/revised download is available only when retrieved.
                    "release_timestamp": "2026-12-10T12:00:00Z",
                    "vintage_date": "2026-12-10",
                    "value": 3.8,
                    "units": "Percent",
                    "frequency": "Monthly",
                    "seasonal_adjustment": "SA",
                    "source": "current/revised fixture",
                    "retrieved_at": "2026-12-10T12:00:00Z",
                    "source_version": "not revision-safe",
                }
            ]
        )
    )


def test_current_revised_download_cannot_enter_old_snapshot() -> None:
    snapshot = asof_macro_snapshot(_current_only_row(), "2019-02-01T23:59:59-05:00")
    assert snapshot.empty


def test_explicit_post_cutoff_release_raises() -> None:
    bad = _current_only_row().copy()
    bad["information_cutoff"] = pd.Timestamp("2019-02-01T23:59:59-05:00")
    with pytest.raises(LeakageError, match="post-cutoff"):
        assert_snapshot_is_point_in_time(bad)


def test_training_outcomes_must_strictly_precede_forecast() -> None:
    with pytest.raises(LeakageError, match="not before"):
        assert_training_precedes_forecast(
            pd.Series(pd.to_datetime(["2024-01-01", "2024-02-01"])), "2024-02-01"
        )
    assert_training_precedes_forecast(
        pd.Series(pd.to_datetime(["2024-01-01", "2024-01-31"])), "2024-02-01"
    )
