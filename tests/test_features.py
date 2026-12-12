from __future__ import annotations

import numpy as np
import pandas as pd

from macrocurve.data.schemas import validate_macro_observations
from macrocurve.features.macro import build_macro_features


def _macro_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(series: str, reference: pd.Timestamp, value: float, frequency: str = "Monthly") -> None:
        release = reference + (
            pd.DateOffset(months=1) if frequency == "Monthly" else pd.DateOffset(months=2)
        )
        rows.append(
            {
                "series_id": series,
                "observation_date": reference,
                "reference_period": reference,
                "release_timestamp": release + pd.Timedelta(days=14, hours=23),
                "vintage_date": (release + pd.Timedelta(days=14)).normalize(),
                "value": value,
                "units": "fixture units",
                "frequency": frequency,
                "seasonal_adjustment": "SA",
                "source": "test",
                "retrieved_at": "2024-04-01T00:00:00Z",
                "source_version": "fixture",
            }
        )

    months = pd.date_range("2023-01-01", "2024-01-01", freq="MS")
    for i, month in enumerate(months):
        add("CPIAUCSL", month, 100 + (20 / 12) * i)
        add("PCEPILFE", month, 100 + (2.4 / 12) * i)
        add("UNRATE", month, 4.0 + 0.05 * i)
        add("PAYEMS", month, 150_000 + 200 * i)
    add("GDPC1", pd.Timestamp("2023-07-01"), 22_000, "Quarterly")
    add("GDPC1", pd.Timestamp("2023-10-01"), 22_220, "Quarterly")
    add("DFF", pd.Timestamp("2024-01-01"), 5.33)
    return validate_macro_observations(pd.DataFrame(rows))


def test_macro_feature_formulas_use_vintage_history() -> None:
    features = build_macro_features(_macro_fixture(), "2024-03-01T23:59:59-05:00")
    assert np.isclose(features["inflation_yoy"], 20.0)
    assert np.isclose(features["inflation_gap_2pct"], 18.0)
    assert np.isclose(features["unemployment_3m_change"], 0.15)
    assert np.isclose(features["payroll_1m_change"], 200.0)
    assert np.isclose(features["payroll_3m_avg_change"], 200.0)
    assert np.isclose(features["effective_policy_rate"], 5.33)
    assert features["latest_macro_release"] <= features["information_cutoff"]


def test_late_revision_does_not_change_earlier_features() -> None:
    observations = _macro_fixture()
    revision = (
        observations.loc[
            (observations["series_id"] == "CPIAUCSL")
            & (observations["reference_period"] == pd.Timestamp("2024-01-01"))
        ]
        .iloc[0]
        .copy()
    )
    revision["release_timestamp"] = pd.Timestamp("2024-03-20T23:59:59Z")
    revision["vintage_date"] = pd.Timestamp("2024-03-20")
    revision["value"] = 999.0
    revised = validate_macro_observations(
        pd.concat([observations, revision.to_frame().T], ignore_index=True)
    )
    before = build_macro_features(observations, "2024-03-01T23:59:59-05:00")
    with_late_revision = build_macro_features(revised, "2024-03-01T23:59:59-05:00")
    assert with_late_revision["inflation_yoy"] == before["inflation_yoy"]
