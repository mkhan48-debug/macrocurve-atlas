from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macrocurve.data.policy import build_policy_events
from macrocurve.data.schemas import MACRO_COLUMNS, TREASURY_COLUMNS
from macrocurve.research import (
    EXPECTED_INPUT_SCHEMAS,
    LiveRunConfig,
    assemble_research_dataset,
    build_yield_change_targets,
    input_schema_markdown,
)


def _macro_row(
    series_id: str,
    reference_period: pd.Timestamp,
    release_timestamp: pd.Timestamp,
    value: float,
    *,
    frequency: str,
    units: str,
) -> dict[str, object]:
    return {
        "series_id": series_id,
        "observation_date": reference_period,
        "reference_period": reference_period,
        "release_timestamp": release_timestamp,
        "vintage_date": release_timestamp.normalize().tz_localize(None),
        "value": value,
        "units": units,
        "frequency": frequency,
        "seasonal_adjustment": "seasonally adjusted",
        "source": "fixture_primary_source",
        "retrieved_at": pd.Timestamp("2026-12-01", tz="UTC"),
        "source_version": "fixture-v1",
    }


def _macro_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    months = pd.date_range("2020-01-01", "2022-02-01", freq="MS")
    for index, reference in enumerate(months):
        monthly_release = (reference + pd.DateOffset(months=1, days=14)).tz_localize(
            "America/New_York"
        )
        rows.extend(
            [
                _macro_row(
                    "CPIAUCSL",
                    reference,
                    monthly_release,
                    255.0 + index * 0.8,
                    frequency="monthly",
                    units="index",
                ),
                _macro_row(
                    "PCEPILFE",
                    reference,
                    monthly_release,
                    110.0 + index * 0.25,
                    frequency="monthly",
                    units="index",
                ),
                _macro_row(
                    "UNRATE",
                    reference,
                    monthly_release,
                    4.2 - min(index, 18) * 0.03,
                    frequency="monthly",
                    units="percent",
                ),
                _macro_row(
                    "PAYEMS",
                    reference,
                    monthly_release,
                    145_000.0 + index * 180.0,
                    frequency="monthly",
                    units="thousands",
                ),
                _macro_row(
                    "DFF",
                    reference,
                    (reference + pd.Timedelta(days=1)).tz_localize("America/New_York"),
                    0.08,
                    frequency="daily",
                    units="percent",
                ),
            ]
        )
    quarters = pd.date_range("2020-03-31", "2021-12-31", freq="QE")
    for index, reference in enumerate(quarters):
        rows.append(
            _macro_row(
                "GDPC1",
                reference,
                (reference + pd.Timedelta(days=28)).tz_localize("America/New_York"),
                20_000.0 + index * 175.0,
                frequency="quarterly",
                units="billions",
            )
        )

    # The December CPI value is revised only after the first meeting cutoff.
    initial = next(
        row
        for row in rows
        if row["series_id"] == "CPIAUCSL"
        and pd.Timestamp(row["reference_period"]) == pd.Timestamp("2021-12-01")
    )
    revision = dict(initial)
    revision["release_timestamp"] = pd.Timestamp("2022-03-01 08:30", tz="America/New_York")
    revision["vintage_date"] = pd.Timestamp("2022-03-01")
    revision["value"] = float(initial["value"]) + 0.2
    rows.append(revision)
    return pd.DataFrame(rows, columns=MACRO_COLUMNS)


def _treasury_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    dates = pd.date_range("2022-01-03", "2022-04-15", freq="B")
    for date_index, curve_date in enumerate(dates):
        for maturity in (3, 24, 60, 120, 360):
            rows.append(
                {
                    "date": curve_date,
                    "maturity_months": maturity,
                    "yield_percent": 0.5 + date_index * 0.01 + maturity / 1_200,
                    "availability_flag": True,
                    "source": "US Treasury fixture",
                    "retrieved_at": pd.Timestamp("2026-12-01", tz="UTC"),
                    "methodology_regime": "monotone_convex_2021_present",
                }
            )
    return pd.DataFrame(rows, columns=TREASURY_COLUMNS)


def _policy_fixture() -> pd.DataFrame:
    return build_policy_events(
        [
            {
                "decision_date": "2022-01-26",
                "meeting_start_date": "2022-01-25",
                "meeting_end_date": "2022-01-26",
                "target_lower_before": 0.00,
                "target_upper_before": 0.25,
                "target_lower_after": 0.00,
                "target_upper_after": 0.25,
                "source_document_id": "fomc-2022-01-26",
            },
            {
                "decision_date": "2022-03-16",
                "meeting_start_date": "2022-03-15",
                "meeting_end_date": "2022-03-16",
                "target_lower_before": 0.00,
                "target_upper_before": 0.25,
                "target_lower_after": 0.25,
                "target_upper_after": 0.50,
                "source_document_id": "fomc-2022-03-16",
            },
        ]
    )


def _live_config() -> LiveRunConfig:
    return LiveRunConfig(
        primary_horizon_business_days=5,
        minimum_training_observations=2,
        test_end=None,
    )


def test_real_assembly_is_release_aware_and_target_ready() -> None:
    dataset = assemble_research_dataset(
        _macro_fixture(),
        _treasury_fixture(),
        _policy_fixture(),
        config=_live_config(),
    )
    features = dataset.meeting_features

    assert features["target_action_class"].tolist() == ["hold", "hike"]
    assert features["target_action_bps"].tolist() == pytest.approx([0.0, 25.0])
    assert (features["treasury_predictor_date"] < features["decision_date"]).all()
    assert features["yield_2y_change_bp"].tolist() == pytest.approx([5.0, 5.0])
    assert features["yield_10y_change_bp"].tolist() == pytest.approx([5.0, 5.0])
    assert features["spread_2s10s_change_bp"].tolist() == pytest.approx([0.0, 0.0])
    assert features["yield_targets_complete"].all()
    assert features["dataset_kind"].eq("live_point_in_time").all()
    assert features["live_config_fingerprint"].nunique() == 1
    assert dataset.manifest()["meeting_rows"] == 2
    dataset.assert_no_leakage()

    december_cpi = dataset.macro_vintage_audit.loc[
        (dataset.macro_vintage_audit["series_id"] == "CPIAUCSL")
        & (dataset.macro_vintage_audit["reference_period"] == pd.Timestamp("2021-12-01"))
    ]
    first_value = december_cpi.loc[
        december_cpi["decision_date"] == pd.Timestamp("2022-01-26"), "value"
    ].item()
    second_value = december_cpi.loc[
        december_cpi["decision_date"] == pd.Timestamp("2022-03-16"), "value"
    ].item()
    assert second_value - first_value == pytest.approx(0.2)


def test_target_builder_preserves_missing_exact_maturity() -> None:
    curve = _treasury_fixture()
    outcome_date = pd.Timestamp("2022-02-01")
    unavailable = (curve["date"] == outcome_date) & (curve["maturity_months"] == 120)
    curve.loc[unavailable, "yield_percent"] = np.nan
    curve.loc[unavailable, "availability_flag"] = False
    meetings = pd.DataFrame(
        {
            "decision_date": [pd.Timestamp("2022-01-26")],
            "treasury_predictor_date": [pd.Timestamp("2022-01-25")],
        }
    )

    targets = build_yield_change_targets(
        curve,
        meetings,
        horizon_business_days=5,
    )

    assert targets["yield_2y_change_bp"].item() == pytest.approx(5.0)
    assert np.isnan(targets["yield_10y_change_bp"].item())
    assert np.isnan(targets["spread_2s10s_change_bp"].item())
    assert not targets["yield_targets_complete"].item()


def test_live_configuration_and_schema_contract_are_stable() -> None:
    first = _live_config()
    second = _live_config()

    assert first.fingerprint == second.fingerprint
    assert first.evaluation_segment("2014-01-01") == "train"
    assert first.evaluation_segment("2019-01-01") == "validation"
    assert first.evaluation_segment("2024-01-01") == "locked_test"
    assert set(EXPECTED_INPUT_SCHEMAS) == {
        "macro_observation",
        "treasury_curve",
        "policy_event",
    }
    rendered = input_schema_markdown()
    assert "release_timestamp" in rendered
    assert "availability_flag" in rendered
    assert "source_document_id" in rendered


def test_config_rejects_a_spread_maturity_without_an_exact_target() -> None:
    with pytest.raises(ValueError, match="spread maturities"):
        LiveRunConfig(target_maturities_months=(24,), spread_pair_months=(24, 120))
