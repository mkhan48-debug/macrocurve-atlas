"""Bureau of Labor Statistics adapter.

BLS public-series responses do not provide revision vintages.  Consequently this
adapter timestamps values at retrieval time instead of pretending they were known
historically.  Such rows are safe for current analysis but will be excluded from
older point-in-time snapshots.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from macrocurve.data.schemas import MACRO_COLUMNS, validate_macro_observations


@dataclass(frozen=True)
class BLSClient:
    endpoint: str = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
    timeout_seconds: int = 30
    registration_key: str | None = None
    user_agent: str = "MacroCurve-Atlas/1.0 (research; contact in repository)"

    def observations(
        self,
        series_ids: list[str],
        start_year: int,
        end_year: int,
        *,
        metadata: dict[str, dict[str, str]] | None = None,
        retrieved_at: datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        body: dict[str, Any] = {
            "seriesid": series_ids,
            "startyear": str(start_year),
            "endyear": str(end_year),
        }
        if self.registration_key:
            body["registrationkey"] = self.registration_key
        request = Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": self.user_agent},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                payload = json.load(response)
        except Exception as exc:  # pragma: no cover - network behavior
            raise RuntimeError(f"BLS request failed: {exc}") from exc
        if payload.get("status") != "REQUEST_SUCCEEDED":
            raise RuntimeError(f"BLS request failed: {payload.get('message', payload)}")

        retrieved = pd.Timestamp(retrieved_at or datetime.now(UTC))
        if retrieved.tzinfo is None:
            retrieved = retrieved.tz_localize("UTC")
        else:
            retrieved = retrieved.tz_convert("UTC")
        details = metadata or {}
        rows: list[dict[str, object]] = []
        for series in payload.get("Results", {}).get("series", []):
            series_id = series["seriesID"]
            info = details.get(series_id, {})
            for record in series.get("data", []):
                period = record.get("period", "")
                if period == "M13" or not period.startswith("M"):
                    continue
                reference = pd.Timestamp(year=int(record["year"]), month=int(period[1:]), day=1)
                rows.append(
                    {
                        "series_id": series_id,
                        "observation_date": reference,
                        "reference_period": reference,
                        # Deliberately not backdated: public BLS history is not a vintage archive.
                        "release_timestamp": retrieved,
                        "vintage_date": retrieved.tz_localize(None).normalize(),
                        "value": pd.to_numeric(record.get("value"), errors="coerce"),
                        "units": info.get("units", "source units"),
                        "frequency": "Monthly",
                        "seasonal_adjustment": info.get("seasonal_adjustment", "see series id"),
                        "source": "U.S. Bureau of Labor Statistics public API (current/revised)",
                        "retrieved_at": retrieved,
                        "source_version": "retrieval-time snapshot; not revision-safe",
                    }
                )
        if not rows:
            return pd.DataFrame(columns=MACRO_COLUMNS)
        return validate_macro_observations(pd.DataFrame(rows))
