"""Official FOMC meeting history and federal-funds target construction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from html import unescape
from io import StringIO
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

from macrocurve.data.policy import build_policy_events
from macrocurve.data.schemas import MACRO_COLUMNS, validate_macro_observations

FED_BASE = "https://www.federalreserve.gov"
FRED_RATES_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?"
    "id=DFEDTARL,DFEDTARU,DFEDTAR,DFF"
)
FRED_SOURCE = "Federal Reserve Bank of St. Louis FRED"

_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _month(value: str) -> int:
    key = value.strip().lower().rstrip(".")
    if key not in _MONTHS:
        raise ValueError(f"Unrecognized month name: {value!r}")
    return _MONTHS[key]


def parse_meeting_heading(heading: str, year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Parse Fed headings such as ``Jan/Feb 31-1 Meeting - 2017``."""

    text = re.sub(r"\([^)]*\)", "", heading)
    text = re.sub(
        r"\s+(?:Meeting|Conference Call)\s*-\s*\d{4}.*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    cross_slash = re.fullmatch(r"([A-Za-z.]+)/([A-Za-z.]+)\s+(\d{1,2})-(\d{1,2})", text)
    cross_named = re.fullmatch(
        r"([A-Za-z.]+)\s+(\d{1,2})-([A-Za-z.]+)\s+(\d{1,2})", text
    )
    same_range = re.fullmatch(r"([A-Za-z.]+)\s+(\d{1,2})-(\d{1,2})", text)
    one_day = re.fullmatch(r"([A-Za-z.]+)\s+(\d{1,2})", text)
    if cross_slash:
        start_month, end_month = _month(cross_slash.group(1)), _month(cross_slash.group(2))
        start_day, end_day = int(cross_slash.group(3)), int(cross_slash.group(4))
    elif cross_named:
        start_month, end_month = _month(cross_named.group(1)), _month(cross_named.group(3))
        start_day, end_day = int(cross_named.group(2)), int(cross_named.group(4))
    elif same_range:
        start_month = end_month = _month(same_range.group(1))
        start_day, end_day = int(same_range.group(2)), int(same_range.group(3))
    elif one_day:
        start_month = end_month = _month(one_day.group(1))
        start_day = end_day = int(one_day.group(2))
    else:
        raise ValueError(f"Unrecognized FOMC meeting heading: {heading!r}")
    start_year = year - 1 if start_month == 12 and end_month == 1 else year
    return (
        pd.Timestamp(start_year, start_month, start_day),
        pd.Timestamp(year, end_month, end_day),
    )


def _plain_html(value: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", value)).split())


def parse_historical_year(html: str, year: int) -> list[dict[str, object]]:
    """Extract regular and unscheduled policy meetings from a Fed year page."""

    panels = re.split(r"<div\s+class=[\"']panel\s+panel-default[^>]*>", html, flags=re.I)
    records: list[dict[str, object]] = []
    for panel in panels:
        title_match = re.search(r"<h5[^>]*>(.*?)</h5>", panel, flags=re.I | re.S)
        if title_match is None:
            continue
        heading = _plain_html(title_match.group(1))
        lower = heading.lower()
        statement_match = re.search(
            r"href=[\"']([^\"']+)[\"'][^>]*>\s*Statement\s*</a>",
            panel,
            flags=re.I | re.S,
        )
        is_conference = "conference call" in lower
        if ("meeting" not in lower and not is_conference) or "cancelled" in lower:
            continue
        is_full_meeting = any(
            marker in panel.lower()
            for marker in ("bluebook", "greenbook", "tealbook", "beige book")
        )
        if not is_full_meeting and "unscheduled" not in lower and not (
            is_conference and statement_match
        ):
            continue
        start, end = parse_meeting_heading(heading, year)
        page_url = f"{FED_BASE}/monetarypolicy/fomchistorical{year}.htm"
        source = urljoin(page_url, statement_match.group(1)) if statement_match else page_url
        dated_source = re.search(r"((?:19|20)\d{6})", source)
        announcement = (
            pd.to_datetime(dated_source.group(1), format="%Y%m%d") if dated_source else end
        )
        decision = max(end, announcement)
        records.append(
            {
                "meeting_start_date": start,
                "meeting_end_date": end,
                "decision_date": decision,
                "source_document_id": source,
                "event_kind": "conference_statement" if is_conference else "meeting",
            }
        )
    return records


def parse_current_calendar(html: str, start_year: int, end_year: int) -> list[dict[str, object]]:
    """Extract dated policy statements from the current official calendar."""

    records: list[dict[str, object]] = []
    for value in sorted(set(re.findall(r"monetary(20\d{6})a\.htm", html, flags=re.I))):
        decision = pd.to_datetime(value, format="%Y%m%d")
        if not start_year <= decision.year <= end_year:
            continue
        records.append(
            {
                "meeting_start_date": decision - pd.Timedelta(days=1),
                "meeting_end_date": decision,
                "decision_date": decision,
                "source_document_id": (
                    f"{FED_BASE}/newsevents/pressreleases/monetary{value}a.htm"
                ),
                "event_kind": "meeting",
            }
        )
    return records


def parse_fred_rates(content: bytes) -> pd.DataFrame:
    frame = pd.read_csv(StringIO(content.decode("utf-8")))
    if "observation_date" not in frame.columns:
        raise ValueError("FRED rates download has no observation_date column")
    frame["observation_date"] = pd.to_datetime(frame["observation_date"], errors="raise")
    for column in ("DFEDTARL", "DFEDTARU", "DFEDTAR", "DFF"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("observation_date").reset_index(drop=True)


def _target_on_or_before(rates: pd.DataFrame, day: pd.Timestamp) -> tuple[float, float]:
    rows = rates.loc[rates["observation_date"] <= day]
    if rows.empty:
        raise ValueError(f"No target-rate observation exists on or before {day.date()}")
    record = rows.iloc[-1]
    if pd.notna(record["DFEDTARL"]) and pd.notna(record["DFEDTARU"]):
        return float(record["DFEDTARL"]), float(record["DFEDTARU"])
    if pd.notna(record["DFEDTAR"]):
        target = float(record["DFEDTAR"])
        return target, target
    raise ValueError(f"No target-rate value exists on or before {day.date()}")


def build_official_policy_events(
    meetings: list[dict[str, object]], rates: pd.DataFrame
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for meeting in meetings:
        decision = pd.Timestamp(meeting["decision_date"]).normalize()
        before = _target_on_or_before(rates, decision - pd.Timedelta(days=1))
        after = _target_on_or_before(rates, decision + pd.Timedelta(days=3))
        if meeting.get("event_kind") == "conference_statement" and before == after:
            continue
        records.append(
            {
                **meeting,
                "target_lower_before": before[0],
                "target_upper_before": before[1],
                "target_lower_after": after[0],
                "target_upper_after": after[1],
            }
        )
    return build_policy_events(records)


def effective_rate_observations(
    rates: pd.DataFrame,
    *,
    start: str | pd.Timestamp = "1993-01-01",
    end: str | pd.Timestamp = "2024-12-31",
    retrieved_at: datetime | pd.Timestamp | None = None,
    source_version: str = "fredgraph",
) -> pd.DataFrame:
    """Represent the final EFFR as a conservatively next-day-available series."""

    selected = rates.loc[
        rates["observation_date"].between(pd.Timestamp(start), pd.Timestamp(end))
        & rates["DFF"].notna()
    ].copy()
    retrieved = pd.Timestamp(retrieved_at or datetime.now(UTC))
    if retrieved.tzinfo is None:
        retrieved = retrieved.tz_localize("UTC")
    else:
        retrieved = retrieved.tz_convert("UTC")
    releases = (
        selected["observation_date"]
        + pd.Timedelta(days=1, hours=15)
    ).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    output = pd.DataFrame(
        {
            "series_id": "DFF",
            "observation_date": selected["observation_date"],
            "reference_period": selected["observation_date"],
            "release_timestamp": releases,
            "vintage_date": releases.dt.tz_localize(None).dt.normalize(),
            "value": selected["DFF"],
            "units": "percent",
            "frequency": "daily",
            "seasonal_adjustment": "not seasonally adjusted",
            "source": FRED_SOURCE,
            "retrieved_at": retrieved,
            "source_version": source_version,
        },
        columns=MACRO_COLUMNS,
    )
    return validate_macro_observations(output)


@dataclass(frozen=True)
class FOMCClient:
    """Retrieve the official meeting calendar and target-rate history."""

    timeout_seconds: int = 180
    user_agent: str = "MacroCurve-Atlas/1.0 (historical research)"

    def _get(self, url: str) -> bytes:
        last_error: requests.RequestException | None = None
        for _ in range(3):
            try:
                response = requests.get(
                    url,
                    timeout=self.timeout_seconds,
                    headers={"User-Agent": self.user_agent},
                )
                response.raise_for_status()
                return response.content
            except requests.RequestException as error:
                last_error = error
        assert last_error is not None
        raise last_error

    def _cached_or_get(self, url: str, path: Path | None) -> bytes:
        if path is not None and path.exists() and path.stat().st_size:
            return path.read_bytes()
        content = self._get(url)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return content

    def fetch(
        self,
        *,
        start_year: int = 1994,
        end_year: int = 2024,
        raw_directory: str | Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
        raw_path = Path(raw_directory) if raw_directory is not None else None
        if raw_path is not None:
            raw_path.mkdir(parents=True, exist_ok=True)
        meetings: list[dict[str, object]] = []
        manifest: list[dict[str, object]] = []
        historical_end = min(end_year, 2020)
        for year in range(start_year, historical_end + 1):
            url = f"{FED_BASE}/monetarypolicy/fomchistorical{year}.htm"
            destination = raw_path / f"fomc_{year}.html" if raw_path is not None else None
            content = self._cached_or_get(url, destination)
            meetings.extend(parse_historical_year(content.decode("utf-8"), year))
            manifest.append(
                {
                    "name": f"FOMC calendar {year}",
                    "publisher": "Board of Governors of the Federal Reserve System",
                    "url": url,
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        if end_year >= 2021:
            url = f"{FED_BASE}/monetarypolicy/fomccalendars.htm"
            destination = raw_path / "fomc_current_calendar.html" if raw_path is not None else None
            content = self._cached_or_get(url, destination)
            meetings.extend(
                parse_current_calendar(content.decode("utf-8"), max(start_year, 2021), end_year)
            )
            manifest.append(
                {
                    "name": "FOMC current calendar",
                    "publisher": "Board of Governors of the Federal Reserve System",
                    "url": url,
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        destination = raw_path / "fred_policy_rates.csv" if raw_path is not None else None
        rates_content = self._cached_or_get(FRED_RATES_URL, destination)
        rates = parse_fred_rates(rates_content)
        manifest.append(
            {
                "name": "Federal funds target range and effective rate",
                "publisher": FRED_SOURCE,
                "url": FRED_RATES_URL,
                "sha256": hashlib.sha256(rates_content).hexdigest(),
            }
        )
        meetings = sorted(meetings, key=lambda record: pd.Timestamp(record["decision_date"]))
        events = build_official_policy_events(meetings, rates)
        dff = effective_rate_observations(
            rates,
            start=f"{start_year - 1}-01-01",
            end=f"{end_year}-12-31",
            source_version=f"sha256:{hashlib.sha256(rates_content).hexdigest()}",
        )
        return events, dff, manifest
