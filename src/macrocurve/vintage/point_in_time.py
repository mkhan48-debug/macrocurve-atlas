"""Leakage-resistant historical information-set reconstruction."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime

import pandas as pd

from macrocurve.data.schemas import validate_macro_observations


class LeakageError(ValueError):
    """Raised when data cross an information or outcome boundary."""


def _to_utc(value: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("America/New_York")
    return timestamp.tz_convert("UTC")


def information_cutoff(
    decision_date: str | date | datetime | pd.Timestamp,
    *,
    timezone: str = "America/New_York",
) -> pd.Timestamp:
    """Return 23:59:59 ET on the previous business day.

    Federal holidays are intentionally not guessed here. If the prior weekday was
    a market holiday, the Treasury selector independently falls back to the latest
    available prior close. The conservative information boundary remains valid.
    """

    day = pd.Timestamp(decision_date)
    if day.tzinfo is not None:
        day = day.tz_convert(timezone).tz_localize(None)
    day = day.normalize() - pd.offsets.BDay(1)
    return (
        (day + pd.Timedelta(hours=23, minutes=59, seconds=59))
        .tz_localize(timezone)
        .tz_convert("UTC")
    )


def asof_macro_history(
    observations: pd.DataFrame,
    cutoff: str | date | datetime | pd.Timestamp,
    *,
    series_ids: Iterable[str] | None = None,
    include_missing_values: bool = False,
) -> pd.DataFrame:
    """Reconstruct every reference period using only revisions known by ``cutoff``.

    The returned table contains at most one row per series/reference period: the
    latest release whose availability timestamp did not cross the cutoff. A later
    revision is never allowed to replace an earlier vintage retroactively.
    """

    normalized = validate_macro_observations(observations)
    boundary = _to_utc(cutoff)
    eligible = normalized.loc[normalized["release_timestamp"] <= boundary].copy()
    if series_ids is not None:
        wanted = set(series_ids)
        eligible = eligible.loc[eligible["series_id"].isin(wanted)]
    if not include_missing_values:
        eligible = eligible.loc[eligible["value"].notna()]
    if eligible.empty:
        result = eligible.copy()
        result["information_cutoff"] = pd.Series(dtype="datetime64[ns, UTC]")
        return result

    # Sort before dropping so the last known revision is retained deterministically.
    eligible = eligible.sort_values(
        ["series_id", "reference_period", "release_timestamp", "vintage_date"], kind="stable"
    )
    eligible = eligible.drop_duplicates(["series_id", "reference_period"], keep="last")
    eligible["information_cutoff"] = boundary
    result = eligible.sort_values(["series_id", "reference_period"], kind="stable").reset_index(
        drop=True
    )
    assert_snapshot_is_point_in_time(result, boundary)
    return result


def asof_macro_snapshot(
    observations: pd.DataFrame,
    cutoff: str | date | datetime | pd.Timestamp,
    *,
    series_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Return the latest known non-missing reference period for each series."""

    history = asof_macro_history(observations, cutoff, series_ids=series_ids)
    if history.empty:
        return history
    snapshot = (
        history.sort_values(["series_id", "reference_period"], kind="stable")
        .drop_duplicates("series_id", keep="last")
        .reset_index(drop=True)
    )
    assert_snapshot_is_point_in_time(snapshot, cutoff)
    return snapshot


def assert_snapshot_is_point_in_time(
    snapshot: pd.DataFrame,
    cutoff: str | date | datetime | pd.Timestamp | None = None,
) -> None:
    """Assert that no release or retrieval-derived revision crosses its cutoff."""

    if snapshot.empty:
        return
    if "release_timestamp" not in snapshot:
        raise LeakageError("snapshot has no release_timestamp audit field")
    releases = pd.to_datetime(snapshot["release_timestamp"], utc=True)
    if cutoff is None:
        if "information_cutoff" not in snapshot:
            raise LeakageError("snapshot has no information_cutoff audit field")
        cutoffs = pd.to_datetime(snapshot["information_cutoff"], utc=True)
    else:
        cutoffs = pd.Series(_to_utc(cutoff), index=snapshot.index)
    leaked = releases > cutoffs
    if leaked.any():
        examples = snapshot.loc[leaked, ["series_id", "reference_period", "release_timestamp"]]
        raise LeakageError(
            f"snapshot contains post-cutoff releases: {examples.to_dict('records')[:3]}"
        )


def build_meeting_snapshot_index(
    observations: pd.DataFrame,
    decision_dates: Iterable[str | date | datetime | pd.Timestamp],
    *,
    series_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Create an auditable long-form snapshot for each monetary-policy meeting."""

    frames: list[pd.DataFrame] = []
    for raw_date in decision_dates:
        decision = pd.Timestamp(raw_date).normalize()
        cutoff = information_cutoff(decision)
        history = asof_macro_history(observations, cutoff, series_ids=series_ids)
        if history.empty:
            continue
        history = history.copy()
        history.insert(0, "decision_date", decision)
        frames.append(history)
    if not frames:
        columns = ["decision_date", *observations.columns, "information_cutoff"]
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))
    result = pd.concat(frames, ignore_index=True)
    assert_snapshot_is_point_in_time(result)
    return result


def assert_training_precedes_forecast(
    training_dates: pd.Series,
    forecast_date: str | date | datetime | pd.Timestamp,
) -> None:
    """Reject a training set containing the forecast date or any later outcome."""

    if training_dates.empty:
        raise LeakageError("training set is empty")
    dates = pd.to_datetime(training_dates)
    boundary = pd.Timestamp(forecast_date)
    if dates.max() >= boundary:
        raise LeakageError(
            f"training outcome date {dates.max()} is not before forecast date {boundary}"
        )
