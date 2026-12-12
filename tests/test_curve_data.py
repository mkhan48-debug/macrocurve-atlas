from __future__ import annotations

import numpy as np
import pandas as pd

from macrocurve.data.treasury import parse_treasury_wide
from macrocurve.features.curve import (
    build_curve_features,
    curve_for_prior_close,
    fit_nelson_siegel,
    nelson_siegel_yield,
)
from macrocurve.vintage.point_in_time import information_cutoff


def test_treasury_parser_preserves_unavailable_maturity() -> None:
    wide = pd.DataFrame(
        {
            "Date": ["07/30/2024"],
            "3 Mo": [5.4],
            "2 Yr": [4.1],
            "10 Yr": [4.0],
            "20 Yr": ["N/A"],
            "30 Yr": [4.3],
        }
    )
    long = parse_treasury_wide(wide, retrieved_at="2024-08-01T00:00:00Z")
    twenty = long.loc[long["maturity_months"] == 240].iloc[0]
    assert not twenty["availability_flag"]
    assert pd.isna(twenty["yield_percent"])
    assert len(long) == 5


def test_nelson_siegel_recovers_known_factors_at_fixed_decay() -> None:
    maturities = np.array([1, 3, 6, 12, 24, 60, 120, 240, 360], dtype=float)
    expected = np.array([4.25, -1.1, 1.65])
    decay = 0.72
    yields = nelson_siegel_yield(maturities / 12, *expected, decay)
    fit = fit_nelson_siegel(maturities, yields, decay=decay)
    assert np.allclose([fit.level, fit.slope, fit.curvature], expected, atol=1e-10)
    assert fit.rmse < 1e-10


def _curve_history() -> pd.DataFrame:
    maturities = [3, 12, 24, 60, 120, 360]
    rows = []
    for i, day in enumerate(pd.bdate_range("2024-07-15", "2024-07-31")):
        yields = nelson_siegel_yield(np.array(maturities) / 12, 4.1 + i * 0.01, -0.6, 0.8, 0.7)
        for maturity, value in zip(maturities, yields, strict=True):
            rows.append(
                {
                    "Date": day,
                    f"{maturity} months": value,
                }
            )
    # Construct canonical table directly because the fixture's headings are dynamic.
    canonical = []
    for i, day in enumerate(pd.bdate_range("2024-07-15", "2024-07-31")):
        yields = nelson_siegel_yield(np.array(maturities) / 12, 4.1 + i * 0.01, -0.6, 0.8, 0.7)
        for maturity, value in zip(maturities, yields, strict=True):
            canonical.append(
                {
                    "date": day,
                    "maturity_months": maturity,
                    "yield_percent": value,
                    "availability_flag": True,
                    "source": "test",
                    "retrieved_at": "2024-08-01T00:00:00Z",
                    "methodology_regime": "test",
                }
            )
    return pd.DataFrame(canonical)


def test_prior_close_rule_excludes_decision_day_curve() -> None:
    cutoff = information_cutoff("2024-07-31")
    selected = curve_for_prior_close(_curve_history(), cutoff)
    assert selected["date"].nunique() == 1
    assert selected["date"].iloc[0] == pd.Timestamp("2024-07-30")


def test_curve_features_are_interpretable_and_auditable() -> None:
    features = build_curve_features(_curve_history(), information_cutoff("2024-07-31"))
    assert features["treasury_predictor_date"] == pd.Timestamp("2024-07-30")
    assert np.isfinite(features["curve_level"])
    assert np.isfinite(features["spread_2s10s"])
    assert np.isfinite(features["yield_momentum_5d"])
    assert features["curve_maturity_count"] == 6
