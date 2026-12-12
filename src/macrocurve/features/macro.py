"""Transparent macroeconomic transformations for meeting snapshots."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime

import numpy as np
import pandas as pd

from macrocurve.vintage.point_in_time import asof_macro_history

DEFAULT_SERIES_MAP: dict[str, str] = {
    "inflation": "CPIAUCSL",
    "pce_inflation": "PCEPILFE",
    "unemployment": "UNRATE",
    "payrolls": "PAYEMS",
    "real_gdp": "GDPC1",
    "effective_policy_rate": "DFF",
}


def _series(history: pd.DataFrame, series_id: str) -> pd.Series:
    rows = history.loc[history["series_id"] == series_id].sort_values("reference_period")
    if rows.empty:
        return pd.Series(dtype=float)
    values = pd.Series(
        rows["value"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(rows["reference_period"]),
        dtype=float,
    )
    return values[~values.index.duplicated(keep="last")].sort_index()


def _latest(series: pd.Series) -> float:
    clean = series.dropna()
    return float(clean.iloc[-1]) if not clean.empty else float("nan")


def _at_or_before(series: pd.Series, target: pd.Timestamp) -> float:
    clean = series.loc[series.index <= target].dropna()
    return float(clean.iloc[-1]) if not clean.empty else float("nan")


def _growth(current: float, past: float, exponent: float = 1.0) -> float:
    if not np.isfinite(current) or not np.isfinite(past) or past == 0:
        return float("nan")
    return float(100 * ((current / past) ** exponent - 1))


def build_macro_features(
    observations: pd.DataFrame,
    cutoff: str | date | datetime | pd.Timestamp,
    *,
    series_map: Mapping[str, str] | None = None,
) -> pd.Series:
    """Build the MVP macro feature block from a vintage-correct history.

    The function accepts the full revision table and performs its own as-of
    reconstruction. This prevents callers from accidentally supplying final values
    while merely labeling them as historical.
    """

    mapping = {**DEFAULT_SERIES_MAP, **(series_map or {})}
    history = asof_macro_history(observations, cutoff, series_ids=mapping.values())
    cutoff_utc = pd.Timestamp(cutoff)
    if cutoff_utc.tzinfo is None:
        cutoff_utc = cutoff_utc.tz_localize("America/New_York")
    cutoff_utc = cutoff_utc.tz_convert("UTC")

    cpi = _series(history, mapping["inflation"])
    pce = _series(history, mapping["pce_inflation"])
    unemployment = _series(history, mapping["unemployment"])
    payrolls = _series(history, mapping["payrolls"])
    gdp = _series(history, mapping["real_gdp"])
    policy_rate = _series(history, mapping["effective_policy_rate"])

    cpi_latest_date = cpi.dropna().index[-1] if not cpi.dropna().empty else pd.NaT
    cpi_latest = _latest(cpi)
    if pd.isna(cpi_latest_date):
        inflation_yoy = inflation_3m_ann = float("nan")
    else:
        inflation_yoy = _growth(
            cpi_latest, _at_or_before(cpi, cpi_latest_date - pd.DateOffset(months=12))
        )
        inflation_3m_ann = _growth(
            cpi_latest,
            _at_or_before(cpi, cpi_latest_date - pd.DateOffset(months=3)),
            exponent=4,
        )

    pce_latest_date = pce.dropna().index[-1] if not pce.dropna().empty else pd.NaT
    pce_yoy = (
        _growth(_latest(pce), _at_or_before(pce, pce_latest_date - pd.DateOffset(months=12)))
        if not pd.isna(pce_latest_date)
        else float("nan")
    )

    unemployment_level = _latest(unemployment)
    unemployment_change = (
        unemployment_level
        - _at_or_before(unemployment, unemployment.dropna().index[-1] - pd.DateOffset(months=3))
        if not unemployment.dropna().empty
        else float("nan")
    )
    payroll_changes = payrolls.diff().dropna()
    payroll_1m_change = _latest(payroll_changes)
    payroll_3m_avg_change = (
        float(payroll_changes.iloc[-3:].mean()) if len(payroll_changes) >= 1 else float("nan")
    )

    if len(gdp.dropna()) >= 2:
        real_gdp_growth = _growth(
            float(gdp.dropna().iloc[-1]), float(gdp.dropna().iloc[-2]), exponent=4
        )
    else:
        real_gdp_growth = float("nan")

    latest_release = history["release_timestamp"].max() if not history.empty else pd.NaT
    return pd.Series(
        {
            "information_cutoff": cutoff_utc,
            "latest_macro_release": latest_release,
            "inflation_yoy": inflation_yoy,
            "inflation_3m_ann": inflation_3m_ann,
            "inflation_gap_2pct": inflation_yoy - 2 if np.isfinite(inflation_yoy) else float("nan"),
            "core_pce_yoy": pce_yoy,
            "unemployment_rate": unemployment_level,
            "unemployment_3m_change": unemployment_change,
            "payroll_1m_change": payroll_1m_change,
            "payroll_3m_avg_change": payroll_3m_avg_change,
            "real_gdp_growth": real_gdp_growth,
            "effective_policy_rate": _latest(policy_rate),
        },
        name="macro_features",
    )
