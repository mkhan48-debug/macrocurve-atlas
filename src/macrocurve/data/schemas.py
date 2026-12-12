"""Canonical tabular schemas and validation.

The project deliberately keeps these contracts as plain pandas data frames.  That
makes source adapters easy to inspect while still providing strict checks at every
pipeline boundary.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

MACRO_COLUMNS = (
    "series_id",
    "observation_date",
    "reference_period",
    "release_timestamp",
    "vintage_date",
    "value",
    "units",
    "frequency",
    "seasonal_adjustment",
    "source",
    "retrieved_at",
    "source_version",
)

TREASURY_COLUMNS = (
    "date",
    "maturity_months",
    "yield_percent",
    "availability_flag",
    "source",
    "retrieved_at",
    "methodology_regime",
)

POLICY_COLUMNS = (
    "decision_date",
    "meeting_start_date",
    "meeting_end_date",
    "target_lower_before",
    "target_upper_before",
    "target_lower_after",
    "target_upper_after",
    "target_mid_before",
    "target_mid_after",
    "action_bps",
    "action_class",
    "source_document_id",
)


class SchemaError(ValueError):
    """Raised when an input violates a canonical data contract."""


def _require_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise SchemaError(f"{name} is missing required columns: {', '.join(missing)}")


def _utc(series: pd.Series, label: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.isna().any():
        bad = series[parsed.isna()].head(3).tolist()
        raise SchemaError(f"{label} contains invalid timestamps: {bad}")
    return parsed


def _dates(series: pd.Series, label: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce").dt.normalize()
    if parsed.isna().any():
        bad = series[parsed.isna()].head(3).tolist()
        raise SchemaError(f"{label} contains invalid dates: {bad}")
    return parsed


def validate_macro_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized copy of a macro-observation table.

    ``release_timestamp`` and ``retrieved_at`` are always UTC-aware.  Release
    timestamps are the operative availability boundary; observation dates never
    stand in for release dates.
    """

    _require_columns(frame, MACRO_COLUMNS, "macro_observation")
    out = frame.loc[:, MACRO_COLUMNS].copy()
    out["series_id"] = out["series_id"].astype("string").str.strip()
    out["observation_date"] = _dates(out["observation_date"], "observation_date")
    out["reference_period"] = _dates(out["reference_period"], "reference_period")
    out["vintage_date"] = _dates(out["vintage_date"], "vintage_date")
    out["release_timestamp"] = _utc(out["release_timestamp"], "release_timestamp")
    out["retrieved_at"] = _utc(out["retrieved_at"], "retrieved_at")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    for column in ("units", "frequency", "seasonal_adjustment", "source", "source_version"):
        out[column] = out[column].fillna("").astype("string")

    if (out["series_id"] == "").any():
        raise SchemaError("series_id must be non-empty")
    if np.isinf(out["value"].to_numpy(dtype=float, na_value=np.nan)).any():
        raise SchemaError("value may be missing but may not be infinite")
    if (out["release_timestamp"].dt.date < out["reference_period"].dt.date).any():
        raise SchemaError("release_timestamp may not precede the referenced period")
    if (out["retrieved_at"] < out["release_timestamp"]).any():
        raise SchemaError("retrieved_at may not precede release_timestamp")

    duplicate_key = ["series_id", "reference_period", "release_timestamp", "vintage_date"]
    if out.duplicated(duplicate_key).any():
        raise SchemaError(f"duplicate macro revision keys found: {duplicate_key}")
    return out.sort_values(duplicate_key, kind="stable").reset_index(drop=True)


def validate_treasury_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized Treasury curve table without filling missing yields."""

    _require_columns(frame, TREASURY_COLUMNS, "treasury_curve")
    out = frame.loc[:, TREASURY_COLUMNS].copy()
    out["date"] = _dates(out["date"], "date")
    out["maturity_months"] = pd.to_numeric(out["maturity_months"], errors="coerce")
    out["yield_percent"] = pd.to_numeric(out["yield_percent"], errors="coerce")
    out["availability_flag"] = out["availability_flag"].astype(bool)
    out["retrieved_at"] = _utc(out["retrieved_at"], "retrieved_at")
    for column in ("source", "methodology_regime"):
        out[column] = out[column].fillna("").astype("string")

    if out["maturity_months"].isna().any() or (out["maturity_months"] <= 0).any():
        raise SchemaError("maturity_months must be positive numbers")
    mismatch = out["availability_flag"] != out["yield_percent"].notna()
    if mismatch.any():
        raise SchemaError("availability_flag must exactly reflect whether yield_percent is present")
    if out.duplicated(["date", "maturity_months"]).any():
        raise SchemaError("treasury_curve has duplicate date/maturity rows")
    return out.sort_values(["date", "maturity_months"], kind="stable").reset_index(drop=True)


def validate_policy_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized policy-event table and verify its derived targets."""

    _require_columns(frame, POLICY_COLUMNS, "policy_event")
    out = frame.loc[:, POLICY_COLUMNS].copy()
    for column in ("decision_date", "meeting_start_date", "meeting_end_date"):
        out[column] = _dates(out[column], column)
    numeric = [
        "target_lower_before",
        "target_upper_before",
        "target_lower_after",
        "target_upper_after",
        "target_mid_before",
        "target_mid_after",
        "action_bps",
    ]
    for column in numeric:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["action_class"] = out["action_class"].astype("string").str.lower()
    out["source_document_id"] = out["source_document_id"].astype("string")
    if out[numeric].isna().any().any():
        raise SchemaError("policy target fields must be numeric and non-missing")
    if not out["action_class"].isin({"cut", "hold", "hike"}).all():
        raise SchemaError("action_class must be one of: cut, hold, hike")
    if (out["meeting_start_date"] > out["meeting_end_date"]).any():
        raise SchemaError("meeting_start_date may not follow meeting_end_date")
    if (out["meeting_end_date"] > out["decision_date"]).any():
        raise SchemaError("meeting_end_date may not follow decision_date")

    expected_before = (out["target_lower_before"] + out["target_upper_before"]) / 2
    expected_after = (out["target_lower_after"] + out["target_upper_after"]) / 2
    expected_bps = (expected_after - expected_before) * 100
    if not np.allclose(out["target_mid_before"], expected_before, atol=1e-8):
        raise SchemaError("target_mid_before is inconsistent with its target range")
    if not np.allclose(out["target_mid_after"], expected_after, atol=1e-8):
        raise SchemaError("target_mid_after is inconsistent with its target range")
    if not np.allclose(out["action_bps"], expected_bps, atol=1e-8):
        raise SchemaError("action_bps is inconsistent with target midpoint change")
    expected_class = np.select(
        [out["action_bps"] < -1e-8, out["action_bps"] > 1e-8],
        ["cut", "hike"],
        default="hold",
    )
    if not (out["action_class"].to_numpy() == expected_class).all():
        raise SchemaError("action_class is inconsistent with action_bps")
    if out["decision_date"].duplicated().any():
        raise SchemaError("policy_event has duplicate decision dates")
    return out.sort_values("decision_date", kind="stable").reset_index(drop=True)
