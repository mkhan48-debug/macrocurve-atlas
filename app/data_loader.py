"""Load processed research artifacts or create an explicit synthetic demo bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class DashboardData:
    """The normalized data contract consumed by the Streamlit application."""

    meetings: pd.DataFrame
    curves: pd.DataFrame
    curve_factors: pd.DataFrame
    vintages: pd.DataFrame
    policy_predictions: pd.DataFrame
    yield_forecasts: pd.DataFrame
    metrics: pd.DataFrame
    audit_trail: pd.DataFrame
    data_dictionary: pd.DataFrame
    manifest: dict[str, Any]
    mode: str
    is_demo: bool
    warnings: list[str] = field(default_factory=list)


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _first_table(directory: Path, names: list[str]) -> tuple[pd.DataFrame | None, Path | None]:
    for name in names:
        candidate = directory / name
        if candidate.exists():
            return _read_table(candidate), candidate
    return None, None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {"records": payload}


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def _demo_bundle() -> DashboardData:
    """Create deterministic, plausible-looking data that cannot be mistaken for evidence."""

    rng = np.random.default_rng(20270225)
    business_dates = pd.bdate_range("2018-01-02", "2025-12-31")
    position = np.linspace(0, 1, len(business_dates))
    shock = np.cumsum(rng.normal(0, 0.012, len(business_dates)))
    level = np.clip(2.25 + 0.75 * np.sin(position * 8.2) + shock, 0.15, 6.25)
    slope = 1.10 * np.cos(position * 6.0) - 0.45 * np.sin(position * 17.0)
    curvature = 0.55 * np.sin(position * 13.0 + 0.7)
    curve_factors = pd.DataFrame(
        {"date": business_dates, "level": level, "slope": slope, "curvature": curvature}
    )

    maturities = np.array([1, 3, 6, 12, 24, 36, 60, 84, 120, 240, 360], dtype=float)
    rows: list[pd.DataFrame] = []
    for index, maturity in enumerate(maturities):
        decay = np.exp(-maturity / 42.0)
        hump = (maturity / 42.0) * decay
        noise = rng.normal(0, 0.012 + index * 0.0006, len(business_dates))
        yield_values = np.clip(level + slope * decay + curvature * hump + noise, 0.01, 8.0)
        rows.append(
            pd.DataFrame(
                {
                    "date": business_dates,
                    "maturity_months": int(maturity),
                    "yield_percent": yield_values,
                    "availability_flag": True,
                    "source": "synthetic_demo",
                    "methodology_regime": "illustrative_nelson_siegel",
                }
            )
        )
    curves = pd.concat(rows, ignore_index=True)

    reference_periods = pd.date_range("2017-01-01", "2025-11-01", freq="MS")
    macro_position = np.linspace(0, 1, len(reference_periods))
    series_values = {
        "CPIAUCSL": 245 + 75 * macro_position + 3.5 * np.sin(macro_position * 9),
        "UNRATE": 4.3 - 0.8 * np.sin(macro_position * 5.5) + 0.35 * np.cos(macro_position * 17),
        "PAYEMS": 146_000 + 17_000 * macro_position + 550 * np.sin(macro_position * 8),
        "GDPC1": 18_000 + 6_500 * macro_position + 180 * np.sin(macro_position * 11),
    }
    vintage_rows: list[dict[str, Any]] = []
    sources = {
        "CPIAUCSL": "Illustrative FRED/ALFRED-style series",
        "UNRATE": "Illustrative BLS/FRED-style series",
        "PAYEMS": "Illustrative BLS/FRED-style series",
        "GDPC1": "Illustrative BEA/FRED-style series",
    }
    scales = {"CPIAUCSL": 0.22, "UNRATE": 0.07, "PAYEMS": 95.0, "GDPC1": 42.0}
    for series_id, final_values in series_values.items():
        revisions = rng.normal(0, scales[series_id], len(reference_periods))
        first_values = final_values - revisions
        lag_days = 28 if series_id == "GDPC1" else 15
        for period, first_value, final_value in zip(
            reference_periods, first_values, final_values, strict=True
        ):
            release = period + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days)
            vintage_rows.extend(
                [
                    {
                        "series_id": series_id,
                        "reference_period": period,
                        "release_timestamp": release,
                        "vintage_date": release,
                        "vintage_label": "first_release",
                        "value": first_value,
                        "source": sources[series_id],
                    },
                    {
                        "series_id": series_id,
                        "reference_period": period,
                        "release_timestamp": release,
                        "vintage_date": pd.Timestamp("2026-01-15"),
                        "vintage_label": "latest_revision",
                        "value": final_value,
                        "source": sources[series_id],
                    },
                ]
            )
    vintages = pd.DataFrame(vintage_rows)

    meeting_dates = business_dates[30::42]
    meeting_index = business_dates.get_indexer(meeting_dates)
    meeting_signal = np.gradient(level[meeting_index]) * 4 + np.gradient(slope[meeting_index]) * 1.5
    meeting_noise = rng.normal(0, 0.12, len(meeting_dates))
    actual_class = np.where(
        meeting_signal + meeting_noise > 0.10,
        "hike",
        np.where(meeting_signal + meeting_noise < -0.10, "cut", "hold"),
    )
    scores = np.column_stack(
        [
            -meeting_signal * 3.0 + rng.normal(0, 0.28, len(meeting_dates)),
            0.85 - np.abs(meeting_signal) * 2.2 + rng.normal(0, 0.22, len(meeting_dates)),
            meeting_signal * 3.0 + rng.normal(0, 0.28, len(meeting_dates)),
        ]
    )
    probabilities = _softmax(scores)
    target_move = pd.Series(actual_class).map({"cut": -0.25, "hold": 0.0, "hike": 0.25}).to_numpy()
    target_mid = np.clip(1.5 + np.cumsum(target_move), 0.0, 6.0)

    curve_wide = curves.pivot(index="date", columns="maturity_months", values="yield_percent")
    monthly_first = (
        vintages.loc[vintages["vintage_label"].eq("first_release")]
        .pivot(index="reference_period", columns="series_id", values="value")
        .sort_index()
    )
    macro_asof = monthly_first.reindex(meeting_dates, method="ffill")
    cpi_yoy = macro_asof["CPIAUCSL"].pct_change(8).fillna(0.02) * 100
    meetings = pd.DataFrame(
        {
            "decision_date": meeting_dates,
            "information_cutoff": meeting_dates - pd.offsets.BDay(1),
            "target_action_class": actual_class,
            "target_mid_after": target_mid,
            "inflation_yoy": cpi_yoy.to_numpy(),
            "inflation_gap_2pct": cpi_yoy.to_numpy() - 2.0,
            "unemployment_rate": macro_asof["UNRATE"].to_numpy(),
            "payroll_level": macro_asof["PAYEMS"].to_numpy(),
            "real_gdp": macro_asof["GDPC1"].to_numpy(),
            "yield_2y": curve_wide.loc[meeting_dates, 24].to_numpy(),
            "yield_10y": curve_wide.loc[meeting_dates, 120].to_numpy(),
            "spread_2s10s": (
                curve_wide.loc[meeting_dates, 120] - curve_wide.loc[meeting_dates, 24]
            ).to_numpy(),
            "curve_level": level[meeting_index],
            "curve_slope": slope[meeting_index],
            "curve_curvature": curvature[meeting_index],
            "data_mode": "synthetic_demo",
        }
    )
    policy_predictions = pd.DataFrame(
        {
            "decision_date": meeting_dates,
            "prob_cut": probabilities[:, 0],
            "prob_hold": probabilities[:, 1],
            "prob_hike": probabilities[:, 2],
            "predicted_class": np.array(["cut", "hold", "hike"])[probabilities.argmax(axis=1)],
            "actual_class": actual_class,
            "model_name": "illustrative_full_logistic",
            "split": np.where(meeting_dates.year >= 2023, "test", "train_or_validation"),
        }
    )

    forecast_dates = business_dates[80::21]
    forecast_indices = business_dates.get_indexer(forecast_dates)
    horizon = 5
    valid = forecast_indices + horizon < len(level)
    forecast_dates = forecast_dates[valid]
    forecast_indices = forecast_indices[valid]
    actual_change = (level[forecast_indices + horizon] - level[forecast_indices]) * 100
    prediction = 0.35 * np.roll(actual_change, 1) + rng.normal(0, 3.8, len(actual_change))
    prediction[0] = 0.0
    interval_width = 10.0 + 2.5 * np.abs(np.sin(np.linspace(0, 6, len(actual_change))))
    yield_forecasts = pd.DataFrame(
        {
            "forecast_date": forecast_dates,
            "target": "10Y",
            "horizon_days": horizon,
            "actual_change_bp": actual_change,
            "prediction_bp": prediction,
            "baseline_bp": 0.0,
            "lower_bp": prediction - interval_width,
            "upper_bp": prediction + interval_width,
            "model_name": "illustrative_ridge",
        }
    )

    clipped = np.clip(probabilities, 1e-9, 1.0)
    actual_index = pd.Series(actual_class).map({"cut": 0, "hold": 1, "hike": 2}).to_numpy()
    policy_log_loss = -np.log(clipped[np.arange(len(clipped)), actual_index]).mean()
    one_hot = np.eye(3)[actual_index]
    policy_brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    model_mae = np.abs(actual_change - prediction).mean()
    baseline_mae = np.abs(actual_change).mean()
    metrics = pd.DataFrame(
        [
            {
                "task": "policy",
                "model": "Full logistic",
                "metric": "Log loss",
                "value": policy_log_loss,
            },
            {
                "task": "policy",
                "model": "Full logistic",
                "metric": "Brier score",
                "value": policy_brier,
            },
            {"task": "yield", "model": "Ridge", "metric": "MAE (bp)", "value": model_mae},
            {"task": "yield", "model": "Persistence", "metric": "MAE (bp)", "value": baseline_mae},
            {
                "task": "yield",
                "model": "Ridge",
                "metric": "Interval coverage",
                "value": np.mean(
                    (actual_change >= prediction - interval_width)
                    & (actual_change <= prediction + interval_width)
                ),
            },
        ]
    )

    audit_rows: list[dict[str, Any]] = []
    feature_map = {
        "CPIAUCSL": "inflation_yoy",
        "UNRATE": "unemployment_rate",
        "PAYEMS": "payroll_level",
        "GDPC1": "real_gdp",
    }
    first_releases = vintages.loc[vintages["vintage_label"].eq("first_release")].copy()
    for meeting in meetings.itertuples(index=False):
        cutoff = pd.Timestamp(meeting.information_cutoff)
        for series_id, feature_name in feature_map.items():
            available = first_releases.loc[
                first_releases["series_id"].eq(series_id)
                & pd.to_datetime(first_releases["release_timestamp"]).le(cutoff)
            ].sort_values("release_timestamp")
            if available.empty:
                continue
            latest = available.iloc[-1]
            audit_rows.append(
                {
                    "decision_date": meeting.decision_date,
                    "information_cutoff": cutoff,
                    "feature": feature_name,
                    "series_id": series_id,
                    "reference_period": latest["reference_period"],
                    "release_timestamp": latest["release_timestamp"],
                    "vintage_date": latest["vintage_date"],
                    "value": latest["value"],
                    "source": latest["source"],
                    "source_version": "synthetic_demo_v1",
                    "eligible": pd.Timestamp(latest["release_timestamp"]) <= cutoff,
                }
            )
    audit_trail = pd.DataFrame(audit_rows)
    data_dictionary = pd.DataFrame(
        [
            [
                "inflation_yoy",
                "CPIAUCSL",
                "Percent",
                "Monthly",
                "First release as of cutoff",
                "12-month percent change",
            ],
            [
                "unemployment_rate",
                "UNRATE",
                "Percent",
                "Monthly",
                "First release as of cutoff",
                "Latest available level",
            ],
            [
                "payroll_level",
                "PAYEMS",
                "Thousands",
                "Monthly",
                "First release as of cutoff",
                "Latest available level",
            ],
            [
                "real_gdp",
                "GDPC1",
                "Billions chained dollars",
                "Quarterly",
                "First release as of cutoff",
                "Latest available level",
            ],
            ["yield_2y", "Treasury 2Y", "Percent", "Daily", "Prior market close", "Par yield"],
            ["yield_10y", "Treasury 10Y", "Percent", "Daily", "Prior market close", "Par yield"],
        ],
        columns=[
            "feature",
            "series_id",
            "units",
            "frequency",
            "release_treatment",
            "transformation",
        ],
    )
    manifest = {
        "snapshot_id": "synthetic-demo-20270225",
        "retrieved_at": "not_applicable_synthetic_data",
        "mode": "synthetic_demo",
        "warning": "Illustrative data generated deterministically for product demonstration only.",
        "sources": [
            "synthetic macro vintages",
            "synthetic Treasury curves",
            "synthetic policy events",
        ],
        "cutoff_convention": "23:59 ET on the business day before the decision",
    }
    return DashboardData(
        meetings=meetings,
        curves=curves,
        curve_factors=curve_factors,
        vintages=vintages,
        policy_predictions=policy_predictions,
        yield_forecasts=yield_forecasts,
        metrics=metrics,
        audit_trail=audit_trail,
        data_dictionary=data_dictionary,
        manifest=manifest,
        mode="Generated synthetic fallback",
        is_demo=True,
        warnings=[
            "No complete processed artifact bundle was found; deterministic demo data are active."
        ],
    )


def _normalize_dates(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


def _demo_policy_baseline(meetings: pd.DataFrame) -> pd.DataFrame:
    """Build a leakage-safe previous-action baseline when demo predictions are absent."""

    if not {"decision_date", "target_action_class"}.issubset(meetings.columns):
        return pd.DataFrame()
    ordered = (
        meetings[["decision_date", "target_action_class"]].dropna().sort_values("decision_date")
    )
    if ordered.empty:
        return pd.DataFrame()
    actions = ordered["target_action_class"].astype(str).str.lower()
    previous = actions.shift(1).fillna("hold")
    probabilities = pd.DataFrame(0.14, index=ordered.index, columns=["cut", "hold", "hike"])
    for action in probabilities.columns:
        probabilities.loc[previous.eq(action), action] = 0.72
    return pd.DataFrame(
        {
            "decision_date": ordered["decision_date"],
            "prob_cut": probabilities["cut"],
            "prob_hold": probabilities["hold"],
            "prob_hike": probabilities["hike"],
            "predicted_class": previous,
            "actual_class": actions,
            "model_name": "previous_action_demo_baseline",
            "split": np.where(
                pd.to_datetime(ordered["decision_date"]).dt.year.ge(2022),
                "test",
                "train_or_validation",
            ),
        }
    ).reset_index(drop=True)


def _demo_yield_baseline(meetings: pd.DataFrame) -> pd.DataFrame:
    """Build a one-step autoregressive demo forecast from already-realized prior outcomes."""

    target_column = next(
        (
            column
            for column in ("yield_10y_change_bp", "yield_2y_change_bp")
            if column in meetings.columns
        ),
        None,
    )
    if target_column is None or "decision_date" not in meetings.columns:
        return pd.DataFrame()
    ordered = meetings[["decision_date", target_column]].dropna().sort_values("decision_date")
    actual = pd.to_numeric(ordered[target_column], errors="coerce")
    prediction = actual.shift(1).fillna(0.0) * 0.25
    residual = actual - prediction
    width = residual.expanding(min_periods=6).std().shift(1).fillna(residual.std()) * 1.28
    width = width.fillna(20.0).clip(lower=5.0)
    return pd.DataFrame(
        {
            "forecast_date": pd.to_datetime(ordered["decision_date"]),
            "target": "10Y" if "10y" in target_column.lower() else "2Y",
            "horizon_days": 5,
            "actual_change_bp": actual,
            "prediction_bp": prediction,
            "baseline_bp": 0.0,
            "lower_bp": prediction - width,
            "upper_bp": prediction + width,
            "model_name": "lagged_change_demo_baseline",
        }
    ).reset_index(drop=True)


def _derive_demo_metrics(policy: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    probability_columns = ["prob_cut", "prob_hold", "prob_hike"]
    if not policy.empty and {"actual_class", *probability_columns}.issubset(policy.columns):
        class_index = (
            policy["actual_class"].astype(str).str.lower().map({"cut": 0, "hold": 1, "hike": 2})
        )
        probability = policy[probability_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
        valid = class_index.notna().to_numpy() & np.isfinite(probability).all(axis=1)
        if valid.any():
            clipped = np.clip(probability[valid], 1e-9, 1.0)
            indices = class_index[valid].astype(int).to_numpy()
            one_hot = np.eye(3)[indices]
            rows.extend(
                [
                    {
                        "task": "policy",
                        "model": "Previous-action baseline",
                        "metric": "Log loss",
                        "value": float(-np.log(clipped[np.arange(len(indices)), indices]).mean()),
                    },
                    {
                        "task": "policy",
                        "model": "Previous-action baseline",
                        "metric": "Brier score",
                        "value": float(np.mean(np.sum((clipped - one_hot) ** 2, axis=1))),
                    },
                ]
            )
    required = {"actual_change_bp", "prediction_bp", "baseline_bp"}
    if not forecasts.empty and required.issubset(forecasts.columns):
        actual = pd.to_numeric(forecasts["actual_change_bp"], errors="coerce")
        prediction = pd.to_numeric(forecasts["prediction_bp"], errors="coerce")
        baseline = pd.to_numeric(forecasts["baseline_bp"], errors="coerce")
        rows.extend(
            [
                {
                    "task": "yield",
                    "model": "Lagged-change baseline",
                    "metric": "MAE (bp)",
                    "value": float((actual - prediction).abs().mean()),
                },
                {
                    "task": "yield",
                    "model": "Persistence",
                    "metric": "MAE (bp)",
                    "value": float((actual - baseline).abs().mean()),
                },
            ]
        )
    return pd.DataFrame(rows)


def _derive_audit(vintages: pd.DataFrame, meetings: pd.DataFrame) -> pd.DataFrame:
    required = {"series_id", "reference_period", "release_timestamp", "value"}
    if not required.issubset(vintages.columns) or not {
        "decision_date",
        "information_cutoff",
    }.issubset(meetings.columns):
        return pd.DataFrame()
    source = vintages.copy()
    source["release_timestamp"] = pd.to_datetime(source["release_timestamp"], errors="coerce")
    if "vintage_label" in source.columns:
        first = source["vintage_label"].astype(str).str.lower().str.contains("first")
        if first.any():
            source = source.loc[first]
    rows: list[dict[str, Any]] = []
    for meeting in meetings.itertuples(index=False):
        cutoff = pd.Timestamp(meeting.information_cutoff)
        for series_id, group in source.loc[source["release_timestamp"].le(cutoff)].groupby(
            "series_id"
        ):
            latest = group.sort_values("release_timestamp").iloc[-1]
            row = latest.to_dict()
            row.update(
                {
                    "decision_date": meeting.decision_date,
                    "information_cutoff": cutoff,
                    "feature": str(series_id).lower(),
                    "eligible": True,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def load_dashboard_data(repo_root: Path) -> DashboardData:
    """Load a complete real/demo artifact bundle, otherwise fall back atomically."""

    processed = repo_root / "data" / "processed"
    metadata = repo_root / "data" / "metadata"
    meetings, meeting_path = _first_table(
        processed,
        ["meeting_features.parquet", "meeting_features.csv", "demo_meeting_features.csv"],
    )
    curves, curve_path = _first_table(
        processed,
        ["treasury_curve.parquet", "treasury_curve.csv", "demo_curves.csv"],
    )
    if meetings is None or curves is None:
        return _demo_bundle()

    required_meeting = {"decision_date", "information_cutoff"}
    required_curve = {"date", "maturity_months", "yield_percent"}
    if not required_meeting.issubset(meetings.columns) or not required_curve.issubset(
        curves.columns
    ):
        demo = _demo_bundle()
        demo.warnings.append(
            "Processed files were present but did not satisfy the dashboard schema."
        )
        return demo

    is_demo = bool(
        (meeting_path and meeting_path.name.startswith("demo_"))
        or (curve_path and curve_path.name.startswith("demo_"))
        or (
            "data_mode" in meetings.columns
            and meetings["data_mode"].astype(str).str.contains("demo|synthetic", case=False).any()
        )
    )
    warnings: list[str] = []
    factors, _ = _first_table(
        processed, ["curve_factors.parquet", "curve_factors.csv", "demo_curve_factors.csv"]
    )
    vintages, _ = _first_table(
        processed, ["macro_vintages.parquet", "macro_vintages.csv", "demo_vintages.csv"]
    )
    policy, _ = _first_table(
        processed,
        ["policy_predictions.parquet", "policy_predictions.csv", "demo_policy_predictions.csv"],
    )
    forecasts, _ = _first_table(
        processed, ["yield_forecasts.parquet", "yield_forecasts.csv", "demo_yield_forecasts.csv"]
    )
    metrics, _ = _first_table(
        processed, ["evaluation_metrics.parquet", "evaluation_metrics.csv", "demo_metrics.csv"]
    )
    audit, _ = _first_table(
        processed,
        [
            "audit_trail.parquet",
            "audit_trail.csv",
            "demo_audit_trail.csv",
            "demo_feature_audit.csv",
        ],
    )
    dictionary, _ = _first_table(metadata, ["data_dictionary.csv"])

    optional = {
        "curve factors": factors,
        "macro vintages": vintages,
        "policy predictions": policy,
        "yield forecasts": forecasts,
        "evaluation metrics": metrics,
    }
    for label, value in optional.items():
        if value is None:
            warnings.append(f"Optional artifact unavailable: {label}.")

    meetings = _normalize_dates(meetings, ["decision_date", "information_cutoff"])
    curves = _normalize_dates(curves, ["date"])
    factors = _normalize_dates(factors if factors is not None else pd.DataFrame(), ["date"])
    factors = factors.rename(
        columns={
            "curve_level": "level",
            "curve_slope": "slope",
            "curve_curvature": "curvature",
        }
    )
    vintages = _normalize_dates(
        vintages if vintages is not None else pd.DataFrame(),
        ["reference_period", "release_timestamp", "vintage_date"],
    )
    policy = _normalize_dates(
        policy if policy is not None else pd.DataFrame(), ["decision_date", "date"]
    )
    policy = policy.rename(
        columns={
            "actual": "actual_class",
            "prediction": "predicted_class",
            "model": "model_name",
            "evaluation_segment": "split",
        }
    )
    if "model_name" in policy.columns and policy["model_name"].eq("full_logistic").any():
        policy = policy.loc[policy["model_name"].eq("full_logistic")].reset_index(drop=True)
    forecasts = _normalize_dates(
        forecasts if forecasts is not None else pd.DataFrame(),
        ["forecast_date", "decision_date", "date"],
    )
    forecasts = forecasts.rename(
        columns={
            "decision_date": "forecast_date",
            "actual": "actual_change_bp",
            "prediction": "prediction_bp",
            "lower": "lower_bp",
            "upper": "upper_bp",
            "model": "model_name",
            "horizon_business_days": "horizon_days",
        }
    )
    if "model_name" in forecasts.columns and forecasts["model_name"].eq("ridge").any():
        forecasts = forecasts.loc[forecasts["model_name"].eq("ridge")].reset_index(drop=True)
    if not forecasts.empty and "baseline_bp" not in forecasts.columns:
        forecasts["baseline_bp"] = 0.0
    metrics = metrics if metrics is not None else pd.DataFrame()
    if is_demo and policy.empty:
        policy = _demo_policy_baseline(meetings)
        warnings.append(
            "Policy model artifact unavailable; displaying the previous-action demo baseline."
        )
    if is_demo and forecasts.empty:
        forecasts = _demo_yield_baseline(meetings)
        warnings.append(
            "Yield model artifact unavailable; displaying a lagged-change demo baseline."
        )
    if is_demo and metrics.empty:
        metrics = _derive_demo_metrics(policy, forecasts)
    audit = audit if audit is not None else _derive_audit(vintages, meetings)
    dictionary = dictionary if dictionary is not None else pd.DataFrame()

    manifest = _read_json(metadata / "source_manifest.json")
    if not manifest:
        manifest = _read_json(processed / "run_manifest.json")
    if not manifest:
        warnings.append("No source manifest was found; provenance is incomplete.")
    else:
        if "snapshot_id" not in manifest and "data_snapshot_id" in manifest:
            manifest["snapshot_id"] = manifest["data_snapshot_id"]
        if "sources" not in manifest and isinstance(manifest.get("files"), list):
            manifest["sources"] = [entry.get("path", "unknown") for entry in manifest["files"]]

    return DashboardData(
        meetings=meetings,
        curves=curves,
        curve_factors=factors,
        vintages=vintages,
        policy_predictions=policy,
        yield_forecasts=forecasts,
        metrics=metrics,
        audit_trail=audit,
        data_dictionary=dictionary,
        manifest=manifest,
        mode="Synthetic demo artifacts" if is_demo else "Processed research artifacts",
        is_demo=is_demo,
        warnings=warnings,
    )
