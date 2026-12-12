"""Deterministic synthetic data for a zero-credential project demonstration.

The demo is deliberately realistic enough to exercise every pipeline contract, while
remaining unmistakably synthetic. It must never be presented as historical evidence.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay, MonthBegin

from macrocurve.config import ProjectPaths

DEMO_START = pd.Timestamp("1988-01-01")
DEMO_END = pd.Timestamp("2026-11-30")
DEMO_AS_OF = pd.Timestamp("2026-12-10 17:00:00")
DEMO_SEED = 42
MATURITIES_MONTHS = np.array([1, 3, 6, 12, 24, 36, 60, 84, 120, 240, 360])


@dataclass(frozen=True)
class DemoBundle:
    macro_observations: pd.DataFrame
    treasury_curve: pd.DataFrame
    curve_factors: pd.DataFrame
    policy_events: pd.DataFrame


def _gaussian(index: pd.DatetimeIndex, center: str, width_months: float) -> np.ndarray:
    month_delta = (index.year - pd.Timestamp(center).year) * 12 + (
        index.month - pd.Timestamp(center).month
    )
    return np.exp(-0.5 * (month_delta / width_months) ** 2)


def _nelson_siegel(
    maturity_months: np.ndarray,
    level: np.ndarray,
    slope: np.ndarray,
    curvature: np.ndarray,
    decay: float = 0.0609,
) -> np.ndarray:
    """Evaluate Nelson-Siegel yields with maturities expressed in months."""

    tau = np.asarray(maturity_months, dtype=float)
    loading_1 = (1.0 - np.exp(-decay * tau)) / (decay * tau)
    loading_2 = loading_1 - np.exp(-decay * tau)
    return (
        np.asarray(level)[..., None]
        + np.asarray(slope)[..., None] * loading_1
        + np.asarray(curvature)[..., None] * loading_2
    )


def _monthly_state(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(DEMO_START, DEMO_END, freq="MS")
    t = np.arange(len(dates), dtype=float)
    slow_cycle = np.sin(2 * np.pi * t / 96) + 0.35 * np.sin(2 * np.pi * t / 43)
    demand_shock = 2.6 * _gaussian(dates, "2021-10-01", 12)
    recession_shock = 2.4 * _gaussian(dates, "2009-02-01", 10)
    short_shock = 7.5 * _gaussian(dates, "2020-05-01", 2.2)

    inflation = np.clip(
        2.1
        + 0.75 * slow_cycle
        + demand_shock
        - 0.5 * recession_shock
        + rng.normal(0, 0.12, len(dates)),
        -0.5,
        9.5,
    )
    unemployment = np.clip(
        5.2 - 0.65 * slow_cycle + recession_shock + short_shock + rng.normal(0, 0.08, len(dates)),
        2.8,
        15.0,
    )
    gdp_growth = np.clip(
        2.4
        + 0.9 * slow_cycle
        - 1.7 * recession_shock
        - 6.0 * _gaussian(dates, "2020-05-01", 2.8)
        + rng.normal(0, 0.25, len(dates)),
        -10.0,
        7.0,
    )
    payroll_change = (
        185
        + 45 * slow_cycle
        - 95 * recession_shock
        - 1_250 * _gaussian(dates, "2020-05-01", 1.8)
        + rng.normal(0, 32, len(dates))
    )
    payroll_level = 105_000 + np.cumsum(payroll_change)

    # Build a price index whose year-over-year rate follows the synthetic inflation path.
    monthly_rate = np.power(1 + inflation / 100.0, 1 / 12.0) - 1
    price_index = 100 * np.cumprod(1 + monthly_rate)

    desired_policy = np.clip(1.7 + 1.15 * (inflation - 2.0) - 0.28 * (unemployment - 4.5), 0, 8)
    policy = np.zeros(len(dates))
    policy[0] = 4.0
    for i in range(1, len(dates)):
        policy[i] = np.clip(policy[i - 1] + 0.17 * (desired_policy[i] - policy[i - 1]), 0, 8)

    return pd.DataFrame(
        {
            "date": dates,
            "cpi_index": price_index,
            "inflation_yoy_latent": inflation,
            "unemployment_rate": unemployment,
            "payroll_level": payroll_level,
            "payroll_change": payroll_change,
            "real_gdp_growth": gdp_growth,
            "effective_policy_rate": policy,
            "desired_policy_rate": desired_policy,
        }
    )


def _macro_observations(state: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    retrieved_at = DEMO_AS_OF.tz_localize("America/New_York").tz_convert("UTC").isoformat()
    specs = {
        "CPIAUCSL": ("cpi_index", "index_1982_1984_100", 0.0018),
        "UNRATE": ("unemployment_rate", "percent", 0.035),
        "PAYEMS": ("payroll_level", "thousands_of_persons", 38.0),
        "DFF": ("effective_policy_rate", "percent", 0.018),
    }
    frames: list[pd.DataFrame] = []
    for series_id, (column, units, revision_scale) in specs.items():
        reference = state["date"]
        release = reference + MonthBegin(1) + pd.Timedelta(days=12 if series_id != "PAYEMS" else 5)
        final_values = state[column].to_numpy(float)
        initial_values = final_values + rng.normal(0, revision_scale, len(state))
        initial = pd.DataFrame(
            {
                "series_id": series_id,
                "observation_date": reference,
                "reference_period": reference,
                "release_timestamp": release + pd.Timedelta(hours=8, minutes=30),
                "vintage_date": release,
                "value": initial_values,
                "units": units,
                "frequency": "monthly",
                "seasonal_adjustment": "seasonally_adjusted",
                "source": "synthetic_demo_generator",
                "retrieved_at": retrieved_at,
                "source_version": "initial_release",
            }
        )
        revised = initial.copy()
        revised["release_timestamp"] = release + pd.Timedelta(days=180, hours=8, minutes=30)
        revised["vintage_date"] = release + pd.Timedelta(days=180)
        revised["value"] = final_values
        revised["source_version"] = "later_revision"
        frames.extend([initial, revised])

    # Quarterly growth observations exercise mixed-frequency and delayed-release logic.
    quarterly = state.loc[state["date"].dt.month.isin([3, 6, 9, 12])].copy()
    q_release = quarterly["date"] + MonthBegin(1) + pd.Timedelta(days=27)
    q_final = quarterly["real_gdp_growth"].to_numpy(float)
    q_initial = q_final + rng.normal(0, 0.35, len(quarterly))
    initial = pd.DataFrame(
        {
            "series_id": "GDPC1",
            "observation_date": quarterly["date"].to_numpy(),
            "reference_period": quarterly["date"].to_numpy(),
            "release_timestamp": q_release + pd.Timedelta(hours=8, minutes=30),
            "vintage_date": q_release,
            "value": q_initial,
            "units": "percent_change_annual_rate",
            "frequency": "quarterly",
            "seasonal_adjustment": "seasonally_adjusted_annual_rate",
            "source": "synthetic_demo_generator",
            "retrieved_at": retrieved_at,
            "source_version": "initial_release",
        }
    )
    revised = initial.copy()
    revised["release_timestamp"] = q_release + pd.Timedelta(days=365, hours=8, minutes=30)
    revised["vintage_date"] = q_release + pd.Timedelta(days=365)
    revised["value"] = q_final
    revised["source_version"] = "later_revision"
    frames.extend([initial, revised])
    observations = pd.concat(frames, ignore_index=True)
    observations = observations.loc[observations["release_timestamp"] <= DEMO_AS_OF]
    return observations.sort_values(["series_id", "reference_period", "vintage_date"]).reset_index(
        drop=True
    )


def _curve_data(state: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed + 2)
    dates = pd.bdate_range(DEMO_START, DEMO_END)
    state_daily = (
        state.set_index("date")
        .reindex(dates.union(state["date"]))
        .interpolate(method="time")
        .reindex(dates)
        .ffill()
        .bfill()
    )
    policy = state_daily["effective_policy_rate"].to_numpy(float)
    inflation = state_daily["inflation_yoy_latent"].to_numpy(float)
    growth = state_daily["real_gdp_growth"].to_numpy(float)
    level = np.clip(1.0 + 0.68 * policy + 0.25 * inflation + 0.08 * growth, 0.05, 9.5)
    slope = np.clip(1.9 - 0.48 * policy + 0.15 * growth, -3.5, 4.0)
    curvature = 0.75 * np.sin(np.arange(len(dates)) / 190.0) + 0.15 * rng.normal(size=len(dates))
    yields = _nelson_siegel(MATURITIES_MONTHS, level, slope, curvature)
    yields += rng.normal(0, 0.018, yields.shape)
    yields = np.clip(yields, 0.01, 12.0)

    factors = pd.DataFrame(
        {
            "date": dates,
            "curve_level": level,
            "curve_slope": slope,
            "curve_curvature": curvature,
            "decay": 0.0609,
            "source": "synthetic_demo_generator",
        }
    )
    curve = pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), len(MATURITIES_MONTHS)),
            "maturity_months": np.tile(MATURITIES_MONTHS, len(dates)),
            "yield_percent": yields.reshape(-1),
            "availability_flag": True,
            "source": "synthetic_demo_generator",
            "retrieved_at": DEMO_AS_OF.tz_localize("America/New_York")
            .tz_convert("UTC")
            .isoformat(),
            "methodology_regime": "synthetic_nelson_siegel",
        }
    )
    # Demonstrate that a historically unavailable maturity stays explicit rather than imputed.
    unavailable = (curve["maturity_months"] == 1) & (curve["date"] < pd.Timestamp("2001-01-01"))
    curve.loc[unavailable, "availability_flag"] = False
    curve.loc[unavailable, "yield_percent"] = np.nan
    return curve, factors


def _policy_events(state: pd.DataFrame) -> pd.DataFrame:
    meeting_dates = pd.date_range("1990-02-07", DEMO_END, freq="8W-WED")
    state_indexed = state.set_index("date")
    target_mid = 4.0
    rows: list[dict[str, object]] = []
    for decision_date in meeting_dates:
        state_row = (
            state_indexed.reindex(state_indexed.index.union([decision_date]))
            .interpolate(method="time")
            .loc[decision_date]
        )
        desired = float(state_row["desired_policy_rate"])
        gap = desired - target_mid
        if gap > 0.16:
            action_bps = 25 if gap < 0.7 else 50
        elif gap < -0.16:
            action_bps = -25 if gap > -0.7 else -50
        else:
            action_bps = 0
        before = target_mid
        target_mid = float(np.clip(target_mid + action_bps / 100, 0, 8))
        action_class = "hike" if action_bps > 0 else "cut" if action_bps < 0 else "hold"
        rows.append(
            {
                "decision_date": decision_date,
                "meeting_start_date": decision_date - pd.Timedelta(days=1),
                "meeting_end_date": decision_date,
                "target_lower_before": before - 0.125,
                "target_upper_before": before + 0.125,
                "target_lower_after": target_mid - 0.125,
                "target_upper_after": target_mid + 0.125,
                "target_mid_before": before,
                "target_mid_after": target_mid,
                "action_bps": action_bps,
                "action_class": action_class,
                "source_document_id": "synthetic_demo_generator",
            }
        )
    return pd.DataFrame(rows)


def build_demo_bundle(seed: int = DEMO_SEED) -> DemoBundle:
    state = _monthly_state(seed)
    macro = _macro_observations(state, seed)
    curve, factors = _curve_data(state, seed)
    events = _policy_events(state)
    return DemoBundle(macro, curve, factors, events)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(paths: ProjectPaths, files: Iterable[Path], seed: int) -> dict[str, object]:
    file_entries = [
        {
            "path": str(path.relative_to(paths.root)),
            "sha256": _hash_file(path),
            "bytes": path.stat().st_size,
        }
        for path in files
    ]
    snapshot_material = "".join(entry["sha256"] for entry in file_entries).encode()
    snapshot_id = hashlib.sha256(snapshot_material).hexdigest()[:16]
    manifest: dict[str, object] = {
        "data_snapshot_id": snapshot_id,
        "dataset_kind": "deterministic_synthetic_demo",
        "seed": seed,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "warning": "Synthetic demonstration data. Do not cite as historical evidence.",
        "files": file_entries,
    }
    manifest_path = paths.metadata / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def generate_demo_data(
    paths: ProjectPaths | None = None, seed: int = DEMO_SEED
) -> dict[str, object]:
    """Generate raw synthetic tables and their provenance manifest."""

    paths = (paths or ProjectPaths()).ensure()
    bundle = build_demo_bundle(seed)
    raw_files = {
        paths.raw / "demo_macro_observations.csv": bundle.macro_observations,
        paths.raw / "demo_treasury_curve.csv": bundle.treasury_curve,
        paths.raw / "demo_policy_events.csv": bundle.policy_events,
        paths.interim / "demo_curve_factors.csv": bundle.curve_factors,
    }
    for path, frame in raw_files.items():
        frame.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S")

    dashboard_files = {
        paths.processed / "demo_curves.csv": bundle.treasury_curve,
        paths.processed / "demo_curve_factors.csv": bundle.curve_factors,
        paths.processed / "demo_vintages.csv": bundle.macro_observations.loc[
            bundle.macro_observations["series_id"].isin(["CPIAUCSL", "UNRATE", "PAYEMS"])
        ],
    }
    for path, frame in dashboard_files.items():
        frame.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S")

    return _write_manifest(paths, [*raw_files, *dashboard_files], seed)


def _as_of_history(
    observations: pd.DataFrame, series_id: str, cutoff: pd.Timestamp
) -> pd.DataFrame:
    subset = observations.loc[
        (observations["series_id"] == series_id)
        & (observations["release_timestamp"] <= cutoff)
        & (observations["vintage_date"] <= cutoff)
        & (observations["reference_period"] <= cutoff)
    ].copy()
    if subset.empty:
        return subset
    return (
        subset.sort_values(["reference_period", "vintage_date"])
        .groupby("reference_period", as_index=False)
        .tail(1)
        .sort_values("reference_period")
    )


def _value_lags(history: pd.DataFrame, lags: tuple[int, ...]) -> list[float]:
    values = history["value"].to_numpy(float)
    return [float(values[-1 - lag]) if len(values) > lag else np.nan for lag in lags]


def _curve_wide(curve: pd.DataFrame) -> pd.DataFrame:
    available = curve.loc[curve["availability_flag"] & curve["yield_percent"].notna()]
    return available.pivot(
        index="date", columns="maturity_months", values="yield_percent"
    ).sort_index()


def build_demo_features(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Build meeting-level, release-aware features from the saved demo raw tables."""

    paths = (paths or ProjectPaths()).ensure()
    required = [
        paths.raw / "demo_macro_observations.csv",
        paths.raw / "demo_treasury_curve.csv",
        paths.raw / "demo_policy_events.csv",
        paths.interim / "demo_curve_factors.csv",
    ]
    if any(not path.exists() for path in required):
        generate_demo_data(paths)

    macro = pd.read_csv(
        required[0],
        parse_dates=["observation_date", "reference_period", "release_timestamp", "vintage_date"],
    )
    curve = pd.read_csv(required[1], parse_dates=["date"])
    events = pd.read_csv(
        required[2], parse_dates=["decision_date", "meeting_start_date", "meeting_end_date"]
    )
    events["previous_action_bps"] = events["action_bps"].shift(1).fillna(0.0)
    factors = pd.read_csv(required[3], parse_dates=["date"]).set_index("date").sort_index()
    curve_wide = _curve_wide(curve)
    rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    previous_meeting: pd.Timestamp | None = None

    for event in events.itertuples(index=False):
        decision_date = pd.Timestamp(event.decision_date)
        predictor_date = decision_date - BDay(1)
        cutoff = predictor_date.normalize() + pd.Timedelta(hours=23, minutes=59)

        cpi = _as_of_history(macro, "CPIAUCSL", cutoff)
        unrate = _as_of_history(macro, "UNRATE", cutoff)
        payroll = _as_of_history(macro, "PAYEMS", cutoff)
        gdp = _as_of_history(macro, "GDPC1", cutoff)
        dff = _as_of_history(macro, "DFF", cutoff)
        cpi_0, cpi_3, cpi_12 = _value_lags(cpi, (0, 3, 12))
        u_0, u_3 = _value_lags(unrate, (0, 3))
        p_0, p_1, p_2, p_3 = _value_lags(payroll, (0, 1, 2, 3))

        curve_pos = curve_wide.index.searchsorted(predictor_date, side="right") - 1
        if curve_pos < 20:
            continue
        curve_date = curve_wide.index[curve_pos]
        current_curve = curve_wide.iloc[curve_pos]
        y2 = float(current_curve.get(24, np.nan))
        y10 = float(current_curve.get(120, np.nan))
        y3m = float(current_curve.get(3, np.nan))
        y2_5d = float(curve_wide.iloc[curve_pos - 5].get(24, np.nan))
        y2_20d = float(curve_wide.iloc[curve_pos - 20].get(24, np.nan))
        y2_vol = float(curve_wide[24].iloc[curve_pos - 20 : curve_pos + 1].diff().std())
        factor_date = factors.index[factors.index.searchsorted(curve_date, side="right") - 1]
        factor = factors.loc[factor_date]

        for series_id, history in (
            ("CPIAUCSL", cpi),
            ("UNRATE", unrate),
            ("PAYEMS", payroll),
            ("GDPC1", gdp),
            ("DFF", dff),
        ):
            if history.empty:
                continue
            chosen = history.iloc[-1]
            audit_rows.append(
                {
                    "decision_date": decision_date,
                    "information_cutoff": cutoff,
                    "series_id": series_id,
                    "reference_period": chosen["reference_period"],
                    "release_timestamp": chosen["release_timestamp"],
                    "vintage_date": chosen["vintage_date"],
                    "value": chosen["value"],
                    "source_version": chosen["source_version"],
                    "source": chosen["source"],
                }
            )
        audit_rows.append(
            {
                "decision_date": decision_date,
                "information_cutoff": cutoff,
                "series_id": "UST_CURVE",
                "reference_period": curve_date,
                "release_timestamp": curve_date + pd.Timedelta(hours=15, minutes=30),
                "vintage_date": curve_date,
                "value": y10,
                "source_version": "prior_close",
                "source": "synthetic_demo_generator",
            }
        )

        future_pos = curve_pos + 20
        if future_pos >= len(curve_wide):
            future_2y = future_10y = future_spread = np.nan
        else:
            future = curve_wide.iloc[future_pos]
            future_2y = (float(future.get(24, np.nan)) - y2) * 100
            future_10y = (float(future.get(120, np.nan)) - y10) * 100
            future_spread = (
                (float(future.get(120, np.nan)) - float(future.get(24, np.nan))) - (y10 - y2)
            ) * 100

        payroll_changes = np.array([p_0 - p_1, p_1 - p_2, p_2 - p_3], dtype=float)
        inflation_yoy = 100 * (cpi_0 / cpi_12 - 1) if cpi_12 and np.isfinite(cpi_12) else np.nan
        inflation_3m = 100 * ((cpi_0 / cpi_3) ** 4 - 1) if cpi_3 and np.isfinite(cpi_3) else np.nan
        days_since = (
            (decision_date - previous_meeting).days if previous_meeting is not None else np.nan
        )
        rows.append(
            {
                "decision_date": decision_date,
                "information_cutoff": cutoff,
                "treasury_predictor_date": curve_date,
                "inflation_yoy": inflation_yoy,
                "inflation_3m_ann": inflation_3m,
                "inflation_gap_2pct": inflation_yoy - 2,
                "unemployment_rate": u_0,
                "unemployment_3m_change": u_0 - u_3,
                "payroll_1m_change": p_0 - p_1,
                "payroll_3m_avg_change": float(np.nanmean(payroll_changes)),
                "real_gdp_growth": float(gdp.iloc[-1]["value"]) if not gdp.empty else np.nan,
                "effective_policy_rate": float(dff.iloc[-1]["value"]) if not dff.empty else np.nan,
                "policy_target_mid_before": float(event.target_mid_before),
                "previous_action_bps": float(event.previous_action_bps),
                "yield_2y": y2,
                "yield_10y": y10,
                "spread_2s10s": y10 - y2,
                "spread_3m10y": y10 - y3m,
                "curve_level": float(factor["curve_level"]),
                "curve_slope": float(factor["curve_slope"]),
                "curve_curvature": float(factor["curve_curvature"]),
                "yield_momentum_5d": (y2 - y2_5d) * 100,
                "yield_momentum_20d": (y2 - y2_20d) * 100,
                "yield_volatility_20d": y2_vol * 100,
                "days_since_previous_meeting": days_since,
                "target_action_class": event.action_class,
                "action_bps": event.action_bps,
                "yield_2y_change_bp": future_2y,
                "yield_10y_change_bp": future_10y,
                "spread_2s10s_change_bp": future_spread,
                "dataset_kind": "deterministic_synthetic_demo",
            }
        )
        previous_meeting = decision_date

    features = pd.DataFrame(rows).dropna().reset_index(drop=True)
    feature_path = paths.processed / "demo_meeting_features.csv"
    features.to_csv(feature_path, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    pd.DataFrame(audit_rows).to_csv(
        paths.processed / "demo_feature_audit.csv",
        index=False,
        date_format="%Y-%m-%dT%H:%M:%S",
    )
    return features
