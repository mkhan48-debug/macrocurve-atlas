"""FRED/ALFRED source adapter with revision-preserving output."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from typing import Any, Literal
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from macrocurve.data.schemas import MACRO_COLUMNS, validate_macro_observations


class FredAPIError(RuntimeError):
    """Raised when FRED returns an error or an unusable response."""


@dataclass(frozen=True)
class FredSeriesSpec:
    """Metadata required to normalize a key-free FRED/ALFRED graph download."""

    series_id: str
    units: str
    frequency: str
    seasonal_adjustment: str
    source_name: str = "Federal Reserve Bank of St. Louis FRED"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.series_id):
            raise ValueError(f"unsafe FRED series id: {self.series_id!r}")


DEFAULT_MACRO_SERIES: tuple[FredSeriesSpec, ...] = (
    FredSeriesSpec("CPIAUCSL", "Index 1982-1984=100", "Monthly", "Seasonally Adjusted"),
    FredSeriesSpec("UNRATE", "Percent", "Monthly", "Seasonally Adjusted"),
    FredSeriesSpec("PAYEMS", "Thousands of Persons", "Monthly", "Seasonally Adjusted"),
    FredSeriesSpec("PCEPILFE", "Index 2017=100", "Monthly", "Seasonally Adjusted"),
    FredSeriesSpec("GDPC1", "Billions of Chained 2017 Dollars", "Quarterly", "SAAR"),
    FredSeriesSpec("DFF", "Percent", "Daily", "Not Seasonally Adjusted"),
)


def _retrieval_timestamp(value: datetime | pd.Timestamp | None = None) -> pd.Timestamp:
    timestamp = pd.Timestamp(value or datetime.now(UTC))
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _download_bytes(url: str, *, user_agent: str, timeout_seconds: int) -> bytes:
    request = Request(url, headers={"User-Agent": user_agent})
    try:
        with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
            content = response.read()
    except Exception as exc:  # pragma: no cover - network behavior
        raise FredAPIError(f"Federal Reserve CSV request failed: {exc}") from exc
    if not content or content.lstrip().startswith(b"<"):
        raise FredAPIError("Federal Reserve CSV endpoint returned no CSV data")
    return content


def conservative_release_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """Convert a date-only release marker to 23:59:59 ET, then UTC.

    ALFRED exposes a real-time *date*, not an intraday release time. Treating that
    date as end-of-day prevents the model from using a release earlier than can be
    established from the source metadata.
    """

    day = pd.Timestamp(value).normalize()
    return (
        (day + pd.Timedelta(hours=23, minutes=59, seconds=59))
        .tz_localize("America/New_York")
        .tz_convert("UTC")
    )


@dataclass(frozen=True)
class FredClient:
    """Small, dependency-free client for FRED and ALFRED observations."""

    api_key: str | None = None
    base_url: str = "https://api.stlouisfed.org/fred"
    timeout_seconds: int = 30
    user_agent: str = "MacroCurve-Atlas/1.0 (research; contact in repository)"

    @property
    def resolved_api_key(self) -> str:
        key = self.api_key or os.getenv("FRED_API_KEY")
        if not key:
            raise FredAPIError("FRED_API_KEY is required for FRED/ALFRED API requests")
        return key

    def _get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        query = {**params, "api_key": self.resolved_api_key, "file_type": "json"}
        request = Request(
            f"{self.base_url.rstrip('/')}/{endpoint.lstrip('/')}?{urlencode(query)}",
            headers={"User-Agent": self.user_agent},
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                payload = json.load(response)
        except Exception as exc:  # pragma: no cover - network behavior
            raise FredAPIError(f"FRED request failed: {exc}") from exc
        if "error_message" in payload:
            raise FredAPIError(str(payload["error_message"]))
        return payload

    def series_metadata(self, series_id: str) -> dict[str, Any]:
        payload = self._get_json("series", {"series_id": series_id})
        records = payload.get("seriess", [])
        if not records:
            raise FredAPIError(f"No FRED metadata returned for {series_id}")
        return records[0]

    def observations(
        self,
        series_id: str,
        *,
        observation_start: str | None = None,
        observation_end: str | None = None,
        realtime_start: str = "1776-07-04",
        realtime_end: str = "9999-12-31",
        revision_mode: Literal["revisions", "initial", "latest"] = "revisions",
        all_vintages: bool | None = None,
        units: str | None = None,
        frequency: str | None = None,
        seasonal_adjustment: str | None = None,
        retrieved_at: datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Download observations and return the canonical long revision table.

        ``revision_mode='revisions'`` requests observations by real-time period
        (output type 1) across the supplied real-time range. ``'initial'`` requests
        output type 4, which is explicitly the initial release only. ``'latest'``
        requests the current real-time period. The legacy ``all_vintages`` argument
        is accepted for compatibility and maps True to revisions, False to latest.

        The registered API is the authoritative route when exact release/revision
        periods are required. Never replace it with a current-value CSV in a
        point-in-time experiment.
        """

        if all_vintages is not None:
            revision_mode = "revisions" if all_vintages else "latest"
        if revision_mode not in {"revisions", "initial", "latest"}:
            raise ValueError(f"unsupported revision_mode: {revision_mode}")
        if revision_mode == "latest":
            today = datetime.now(UTC).date().isoformat()
            realtime_start = today
            realtime_end = today

        params: dict[str, Any] = {
            "series_id": series_id,
            "realtime_start": realtime_start,
            "realtime_end": realtime_end,
            "output_type": 4 if revision_mode == "initial" else 1,
            "limit": 100000,
        }
        if observation_start:
            params["observation_start"] = observation_start
        if observation_end:
            params["observation_end"] = observation_end
        payload = self._get_json("series/observations", params)
        records = payload.get("observations", [])
        if not records:
            return pd.DataFrame(columns=MACRO_COLUMNS)

        if any(value is None for value in (units, frequency, seasonal_adjustment)):
            metadata = self.series_metadata(series_id)
            units = units or metadata.get("units", "")
            frequency = frequency or metadata.get("frequency_short", metadata.get("frequency", ""))
            seasonal_adjustment = seasonal_adjustment or metadata.get(
                "seasonal_adjustment_short", metadata.get("seasonal_adjustment", "")
            )

        retrieved = _retrieval_timestamp(retrieved_at)
        rows = []
        for record in records:
            raw_value = record.get("value")
            rows.append(
                {
                    "series_id": series_id,
                    "observation_date": record["date"],
                    "reference_period": record["date"],
                    "release_timestamp": conservative_release_timestamp(record["realtime_start"]),
                    "vintage_date": record["realtime_start"],
                    "value": pd.to_numeric(raw_value, errors="coerce"),
                    "units": units,
                    "frequency": frequency,
                    "seasonal_adjustment": seasonal_adjustment,
                    "source": "Federal Reserve Bank of St. Louis FRED/ALFRED",
                    "retrieved_at": retrieved,
                    "source_version": f"realtime_end={record.get('realtime_end', '')}",
                }
            )
        return validate_macro_observations(pd.DataFrame(rows))


@dataclass(frozen=True)
class FredGraphClient:
    """Credential-free downloader for current/final FRED graph CSVs.

    Graph CSVs do not expose historical release timestamps. Rows are therefore
    stamped at retrieval time and are suitable for current analysis or the
    final-revised ablation only, not for historical point-in-time predictors.
    """

    base_url: str = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    timeout_seconds: int = 60
    user_agent: str = "MacroCurve-Atlas/1.0 (research; contact in repository)"

    def observations(
        self,
        spec: FredSeriesSpec,
        *,
        observation_start: str | None = None,
        observation_end: str | None = None,
        retrieved_at: datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        params: dict[str, str] = {"id": spec.series_id}
        if observation_start:
            params["cosd"] = observation_start
        if observation_end:
            params["coed"] = observation_end
        content = _download_bytes(
            f"{self.base_url}?{urlencode(params)}",
            user_agent=self.user_agent,
            timeout_seconds=self.timeout_seconds,
        )
        raw = pd.read_csv(BytesIO(content), na_values=["."])
        if "observation_date" not in raw or spec.series_id not in raw:
            raise FredAPIError(
                f"FRED graph CSV for {spec.series_id} has unexpected columns: {list(raw)}"
            )
        retrieved = _retrieval_timestamp(retrieved_at)
        rows = pd.DataFrame(
            {
                "series_id": spec.series_id,
                "observation_date": raw["observation_date"],
                "reference_period": raw["observation_date"],
                # Correctly late rather than falsely backdated: graph CSV is current/final data.
                "release_timestamp": retrieved,
                "vintage_date": retrieved.tz_localize(None).normalize(),
                "value": pd.to_numeric(raw[spec.series_id], errors="coerce"),
                "units": spec.units,
                "frequency": spec.frequency,
                "seasonal_adjustment": spec.seasonal_adjustment,
                "source": f"{spec.source_name} graph CSV (current/revised)",
                "retrieved_at": retrieved,
                "source_version": "retrieval-time snapshot; not release-date aligned",
            }
        )
        return validate_macro_observations(rows)

    def bundle(
        self,
        specs: tuple[FredSeriesSpec, ...] | list[FredSeriesSpec] = DEFAULT_MACRO_SERIES,
        **kwargs: Any,
    ) -> pd.DataFrame:
        frames = [self.observations(spec, **kwargs) for spec in specs]
        if not frames:
            return pd.DataFrame(columns=MACRO_COLUMNS)
        return validate_macro_observations(pd.concat(frames, ignore_index=True))


@dataclass(frozen=True)
class AlfredGraphClient:
    """Credential-free point-in-time snapshots from ALFRED graph CSV.

    This route returns values *as of* a requested vintage date, but not the exact
    release timestamp of each row. The canonical ``release_timestamp`` is therefore
    conservatively set to end-of-day on the requested vintage. That preserves the
    information boundary without claiming a finer release history than the endpoint
    supplies. Use :class:`FredClient` with an API key for exact revision periods.
    """

    base_url: str = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
    timeout_seconds: int = 60
    user_agent: str = "MacroCurve-Atlas/1.0 (research; contact in repository)"

    def snapshot(
        self,
        spec: FredSeriesSpec,
        vintage_date: str | pd.Timestamp,
        *,
        observation_start: str | None = None,
        observation_end: str | None = None,
        retrieved_at: datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        vintage = pd.Timestamp(vintage_date).normalize()
        params: dict[str, str] = {"id": spec.series_id, "vintage_date": vintage.date().isoformat()}
        if observation_start:
            params["cosd"] = observation_start
        if observation_end:
            params["coed"] = observation_end
        content = _download_bytes(
            f"{self.base_url}?{urlencode(params)}",
            user_agent=self.user_agent,
            timeout_seconds=self.timeout_seconds,
        )
        raw = pd.read_csv(BytesIO(content), na_values=["."])
        value_columns = [column for column in raw.columns if column != "observation_date"]
        if "observation_date" not in raw or len(value_columns) != 1:
            raise FredAPIError(
                f"ALFRED graph CSV for {spec.series_id} has unexpected columns: {list(raw)}"
            )
        value_column = value_columns[0]
        expected_prefix = f"{spec.series_id}_"
        if not value_column.startswith(expected_prefix):
            raise FredAPIError(
                f"ALFRED returned {value_column!r}; expected a {expected_prefix!r} vintage column"
            )
        returned_vintage = value_column.removeprefix(expected_prefix)
        expected_vintage = vintage.strftime("%Y%m%d")
        if returned_vintage != expected_vintage:
            raise FredAPIError(
                f"ALFRED returned vintage {returned_vintage}, expected {expected_vintage}"
            )
        retrieved = _retrieval_timestamp(retrieved_at)
        rows = pd.DataFrame(
            {
                "series_id": spec.series_id,
                "observation_date": raw["observation_date"],
                "reference_period": raw["observation_date"],
                "release_timestamp": conservative_release_timestamp(vintage),
                "vintage_date": vintage,
                "value": pd.to_numeric(raw[value_column], errors="coerce"),
                "units": spec.units,
                "frequency": spec.frequency,
                "seasonal_adjustment": spec.seasonal_adjustment,
                "source": "Federal Reserve Bank of St. Louis ALFRED graph CSV",
                "retrieved_at": retrieved,
                "source_version": (
                    f"as-of snapshot {expected_vintage}; exact row release times unavailable"
                ),
            }
        )
        return validate_macro_observations(rows)

    def bundle(
        self,
        vintage_date: str | pd.Timestamp,
        specs: tuple[FredSeriesSpec, ...] | list[FredSeriesSpec] = DEFAULT_MACRO_SERIES,
        **kwargs: Any,
    ) -> pd.DataFrame:
        frames = [self.snapshot(spec, vintage_date, **kwargs) for spec in specs]
        if not frames:
            return pd.DataFrame(columns=MACRO_COLUMNS)
        return validate_macro_observations(pd.concat(frames, ignore_index=True))
