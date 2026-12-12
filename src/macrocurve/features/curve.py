"""Nelson-Siegel fitting and leakage-safe Treasury-curve features."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

from macrocurve.data.schemas import validate_treasury_curve


def nelson_siegel_loadings(maturity_years: np.ndarray, decay: float) -> np.ndarray:
    """Return [level, slope, curvature] Nelson-Siegel loadings."""

    tau = np.asarray(maturity_years, dtype=float)
    if (tau <= 0).any() or decay <= 0:
        raise ValueError("maturities and decay must be positive")
    scaled = decay * tau
    slope = -np.expm1(-scaled) / scaled
    curvature = slope - np.exp(-scaled)
    return np.column_stack([np.ones_like(tau), slope, curvature])


def nelson_siegel_yield(
    maturity_years: np.ndarray | list[float],
    level: float,
    slope: float,
    curvature: float,
    decay: float,
) -> np.ndarray:
    loadings = nelson_siegel_loadings(np.asarray(maturity_years, dtype=float), decay)
    return loadings @ np.array([level, slope, curvature], dtype=float)


@dataclass(frozen=True)
class NelsonSiegelFit:
    level: float
    slope: float
    curvature: float
    decay: float
    rmse: float
    n_maturities: int
    curve_date: pd.Timestamp | None = None

    def predict(self, maturity_years: np.ndarray | list[float]) -> np.ndarray:
        return nelson_siegel_yield(
            maturity_years, self.level, self.slope, self.curvature, self.decay
        )

    def as_dict(self) -> dict[str, float | int | pd.Timestamp | None]:
        return {
            "curve_level": self.level,
            "curve_slope": self.slope,
            "curve_curvature": self.curvature,
            "curve_decay": self.decay,
            "curve_fit_rmse": self.rmse,
            "curve_maturity_count": self.n_maturities,
            "curve_date": self.curve_date,
        }


def fit_nelson_siegel(
    maturity_months: np.ndarray | pd.Series | list[float],
    yields_percent: np.ndarray | pd.Series | list[float],
    *,
    decay: float | None = None,
    curve_date: pd.Timestamp | None = None,
) -> NelsonSiegelFit:
    """Fit Nelson-Siegel factors by profiling OLS over a decay grid.

    Grid profiling is deterministic, dependency-light, and avoids fragile nonlinear
    optimization for sparse historical curves. ``decay`` is in inverse years.
    """

    maturities = np.asarray(maturity_months, dtype=float)
    yields = np.asarray(yields_percent, dtype=float)
    keep = np.isfinite(maturities) & np.isfinite(yields) & (maturities > 0)
    maturities = maturities[keep] / 12
    yields = yields[keep]
    if len(yields) < 4:
        raise ValueError("at least four observed maturities are required for Nelson-Siegel fitting")
    if len(np.unique(maturities)) != len(maturities):
        raise ValueError("maturities must be unique")

    candidates = (
        np.array([decay], dtype=float) if decay is not None else np.geomspace(0.04, 5.0, 401)
    )
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for candidate in candidates:
        loadings = nelson_siegel_loadings(maturities, float(candidate))
        betas, *_ = np.linalg.lstsq(loadings, yields, rcond=None)
        residuals = yields - loadings @ betas
        sse = float(residuals @ residuals)
        if best is None or sse < best[0]:
            best = (sse, betas, np.array([float(candidate)]))
    assert best is not None
    sse, betas, selected = best
    return NelsonSiegelFit(
        level=float(betas[0]),
        slope=float(betas[1]),
        curvature=float(betas[2]),
        decay=float(selected[0]),
        rmse=float(np.sqrt(sse / len(yields))),
        n_maturities=len(yields),
        curve_date=pd.Timestamp(curve_date).normalize() if curve_date is not None else None,
    )


def curve_for_prior_close(
    treasury_curve: pd.DataFrame,
    cutoff: str | date | datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Return the latest available market curve no later than ``cutoff``'s date."""

    curve = validate_treasury_curve(treasury_curve)
    timestamp = pd.Timestamp(cutoff)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("America/New_York").tz_localize(None)
    day = timestamp.normalize()
    eligible = curve.loc[curve["date"] <= day]
    if eligible.empty:
        return eligible.copy()
    chosen = eligible["date"].max()
    return (
        eligible.loc[eligible["date"] == chosen]
        .sort_values("maturity_months")
        .reset_index(drop=True)
    )


def _exact_yield(curve: pd.DataFrame, maturity_months: float) -> float:
    values = curve.loc[
        (curve["maturity_months"] == maturity_months) & curve["availability_flag"], "yield_percent"
    ]
    return float(values.iloc[-1]) if not values.empty else float("nan")


def _momentum(series: pd.Series, periods: int) -> float:
    clean = series.dropna()
    if len(clean) <= periods:
        return float("nan")
    return float(clean.iloc[-1] - clean.iloc[-1 - periods])


def build_curve_features(
    treasury_curve: pd.DataFrame,
    cutoff: str | date | datetime | pd.Timestamp,
) -> pd.Series:
    """Build exact-maturity and Nelson-Siegel curve features as of a cutoff.

    Named maturity fields are never interpolated. Nelson-Siegel factors use only
    maturities explicitly marked available on the selected prior close.
    """

    normalized = validate_treasury_curve(treasury_curve)
    selected = curve_for_prior_close(normalized, cutoff)
    if selected.empty:
        raise ValueError("no Treasury curve exists on or before the information cutoff")
    observed = selected.loc[selected["availability_flag"]]
    fit = fit_nelson_siegel(
        observed["maturity_months"],
        observed["yield_percent"],
        curve_date=selected["date"].iloc[0],
    )
    yield_3m = _exact_yield(selected, 3)
    yield_2y = _exact_yield(selected, 24)
    yield_10y = _exact_yield(selected, 120)

    cutoff_date = selected["date"].iloc[0]
    ten_year = (
        normalized.loc[
            (normalized["date"] <= cutoff_date)
            & (normalized["maturity_months"] == 120)
            & normalized["availability_flag"]
        ]
        .sort_values("date")
        .set_index("date")["yield_percent"]
    )
    changes = ten_year.diff().dropna()
    volatility_20d = float(changes.iloc[-20:].std(ddof=1)) if len(changes) >= 2 else float("nan")
    return pd.Series(
        {
            "treasury_predictor_date": cutoff_date,
            "yield_3m": yield_3m,
            "yield_2y": yield_2y,
            "yield_10y": yield_10y,
            "spread_2s10s": yield_10y - yield_2y
            if np.isfinite(yield_10y) and np.isfinite(yield_2y)
            else float("nan"),
            "spread_3m10y": yield_10y - yield_3m
            if np.isfinite(yield_10y) and np.isfinite(yield_3m)
            else float("nan"),
            "yield_momentum_5d": _momentum(ten_year, 5),
            "yield_momentum_20d": _momentum(ten_year, 20),
            "yield_volatility_20d": volatility_20d,
            **fit.as_dict(),
        },
        name="curve_features",
    )
