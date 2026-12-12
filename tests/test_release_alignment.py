from __future__ import annotations

import pandas as pd

from macrocurve.data.schemas import validate_macro_observations
from macrocurve.vintage.point_in_time import (
    asof_macro_history,
    asof_macro_snapshot,
    build_meeting_snapshot_index,
    information_cutoff,
)


def _observations() -> pd.DataFrame:
    rows = [
        # Initial January estimate, then a March revision.
        ("SERIES", "2024-01-01", "2024-02-10T23:59:59-05:00", "2024-02-10", 100.0),
        ("SERIES", "2024-01-01", "2024-03-10T23:59:59-04:00", "2024-03-10", 101.5),
        # February reference period was not available at the first cutoff.
        ("SERIES", "2024-02-01", "2024-03-15T23:59:59-04:00", "2024-03-15", 102.0),
        ("OTHER", "2024-01-01", "2024-02-12T23:59:59-05:00", "2024-02-12", 5.0),
    ]
    return validate_macro_observations(
        pd.DataFrame(
            [
                {
                    "series_id": series,
                    "observation_date": reference,
                    "reference_period": reference,
                    "release_timestamp": release,
                    "vintage_date": vintage,
                    "value": value,
                    "units": "index",
                    "frequency": "Monthly",
                    "seasonal_adjustment": "SA",
                    "source": "test",
                    "retrieved_at": "2024-04-01T00:00:00Z",
                    "source_version": "fixture",
                }
                for series, reference, release, vintage, value in rows
            ]
        )
    )


def test_history_uses_only_revision_known_at_cutoff() -> None:
    history = asof_macro_history(_observations(), "2024-02-20T23:59:59-05:00")
    row = history.loc[history["series_id"] == "SERIES"].iloc[0]
    assert row["reference_period"] == pd.Timestamp("2024-01-01")
    assert row["value"] == 100.0
    assert len(history.loc[history["series_id"] == "SERIES"]) == 1


def test_snapshot_advances_reference_period_without_backdating_revision() -> None:
    snapshot = asof_macro_snapshot(_observations(), "2024-03-20T23:59:59-04:00")
    row = snapshot.loc[snapshot["series_id"] == "SERIES"].iloc[0]
    assert row["reference_period"] == pd.Timestamp("2024-02-01")
    assert row["value"] == 102.0

    history = asof_macro_history(_observations(), "2024-03-20T23:59:59-04:00")
    january = history.loc[
        (history["series_id"] == "SERIES")
        & (history["reference_period"] == pd.Timestamp("2024-01-01"))
    ].iloc[0]
    assert january["value"] == 101.5


def test_information_cutoff_is_previous_business_day_end_of_day_et() -> None:
    cutoff = information_cutoff("2024-07-29")  # Monday
    local = cutoff.tz_convert("America/New_York")
    assert local == pd.Timestamp("2024-07-26T23:59:59", tz="America/New_York")


def test_meeting_snapshot_index_keeps_an_audit_cutoff() -> None:
    indexed = build_meeting_snapshot_index(_observations(), ["2024-02-21", "2024-03-21"])
    assert {"decision_date", "information_cutoff", "release_timestamp"} <= set(indexed)
    assert (indexed["release_timestamp"] <= indexed["information_cutoff"]).all()
