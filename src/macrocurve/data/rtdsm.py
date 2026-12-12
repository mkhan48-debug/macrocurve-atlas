"""Philadelphia Fed real-time macroeconomic vintages.

The Real-Time Data Set for Macroeconomists (RTDSM) publishes one column per
historical information vintage.  This adapter converts those wide workbooks to
MacroCurve Atlas' canonical revision table while retaining the source vintage.
It deliberately uses the documented mid-month vintage boundary, rather than
pretending that a reference period was available on its observation date.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import requests

from macrocurve.data.schemas import MACRO_COLUMNS, validate_macro_observations

RTDSM_SOURCE = "Federal Reserve Bank of Philadelphia RTDSM"
RTDSM_BASE = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "real-time-data/data-files/xlsx"
)


@dataclass(frozen=True)
class RTDSMSeries:
    """Metadata needed to interpret one RTDSM workbook."""

    series_id: str
    workbook: str
    prefix: str
    units: str
    frequency: str
    trailing_periods: int

    @property
    def url(self) -> str:
        return f"{RTDSM_BASE}/{self.workbook}"


RTDSM_SERIES: tuple[RTDSMSeries, ...] = (
    RTDSMSeries("CPIAUCSL", "cpiQvMd.xlsx", "CPI", "index", "monthly", 18),
    RTDSMSeries("UNRATE", "rucQvMd.xlsx", "RUC", "percent", "monthly", 6),
    RTDSMSeries("PAYEMS", "employMvMd.xlsx", "EMPLOY", "thousands", "monthly", 6),
    RTDSMSeries("PCEPILFE", "pconxMvQd.xlsx", "PCONX", "index", "quarterly", 8),
    RTDSMSeries("GDPC1", "routputMvQd.xlsx", "ROUTPUT", "billions", "quarterly", 4),
)


def _sanitized_workbook(content: bytes) -> BytesIO:
    """Repair non-ISO core metadata emitted by an upstream SAS export.

    A historical EMPLOY workbook contains a timestamp such as ``T 9:12``.
    Excel accepts it, but openpyxl correctly rejects it as non-ISO.  Rewriting
    only that package metadata field leaves all workbook cells untouched.
    """

    source = BytesIO(content)
    output = BytesIO()
    with ZipFile(source) as archive, ZipFile(output, "w", ZIP_DEFLATED) as repaired:
        for item in archive.infolist():
            payload = archive.read(item.filename)
            if item.filename == "docProps/core.xml":
                payload = re.sub(rb"T\s+(\d):", rb"T0\1:", payload)
            repaired.writestr(item, payload)
    output.seek(0)
    return output


def _reference_period(value: object) -> pd.Timestamp:
    text = str(value).strip()
    monthly = re.fullmatch(r"(\d{4}):(\d{1,2})", text)
    if monthly:
        return pd.Timestamp(int(monthly.group(1)), int(monthly.group(2)), 1)
    quarterly = re.fullmatch(r"(\d{4}):Q([1-4])", text, flags=re.IGNORECASE)
    if quarterly:
        period = pd.Period(f"{quarterly.group(1)}Q{quarterly.group(2)}", freq="Q")
        return period.end_time.normalize()
    raise ValueError(f"Unrecognized RTDSM reference period: {value!r}")


def _vintage_date(column: object, prefix: str) -> pd.Timestamp:
    label = str(column).strip().upper()
    escaped = re.escape(prefix.upper())
    monthly = re.fullmatch(fr"{escaped}(\d{{2}})M(\d{{1,2}})", label)
    if monthly:
        year = 1900 + int(monthly.group(1))
        if year < 1960:
            year += 100
        return pd.Timestamp(year, int(monthly.group(2)), 15)
    quarterly = re.fullmatch(fr"{escaped}(\d{{2}})Q([1-4])", label)
    if quarterly:
        year = 1900 + int(quarterly.group(1))
        if year < 1960:
            year += 100
        midpoint_month = {1: 2, 2: 5, 3: 8, 4: 11}[int(quarterly.group(2))]
        return pd.Timestamp(year, midpoint_month, 15)
    raise ValueError(f"Unrecognized RTDSM vintage column: {column!r}")


def parse_rtdsm_workbook(
    content: bytes,
    specification: RTDSMSeries,
    *,
    start_vintage: str | pd.Timestamp = "1993-01-01",
    end_vintage: str | pd.Timestamp = "2024-12-31",
    retrieved_at: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Convert one RTDSM workbook to a compact canonical revision table.

    Only the trailing history required by the checked-in feature definitions is
    retained for each vintage.  This is lossless for every MacroCurve feature
    while preventing a redundant multi-million-row Cartesian history.
    """

    frame = pd.read_excel(_sanitized_workbook(content), engine="openpyxl")
    if frame.empty or "DATE" not in frame.columns:
        raise ValueError(f"RTDSM workbook {specification.workbook} has no DATE column")
    reference = frame["DATE"].map(_reference_period)
    start = pd.Timestamp(start_vintage)
    end = pd.Timestamp(end_vintage)
    retrieved = pd.Timestamp(retrieved_at or datetime.now(UTC))
    if retrieved.tzinfo is None:
        retrieved = retrieved.tz_localize("UTC")
    else:
        retrieved = retrieved.tz_convert("UTC")
    digest = hashlib.sha256(content).hexdigest()
    rows: list[pd.DataFrame] = []
    for column in frame.columns[1:]:
        try:
            vintage = _vintage_date(column, specification.prefix)
        except ValueError:
            continue
        if vintage < start or vintage > end:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        usable = pd.DataFrame({"reference_period": reference, "value": values}).dropna()
        usable = usable.loc[usable["reference_period"] <= vintage]
        usable = usable.sort_values("reference_period").tail(specification.trailing_periods)
        if usable.empty:
            continue
        release = (
            (vintage + pd.Timedelta(hours=23, minutes=59))
            .tz_localize("America/New_York")
            .tz_convert("UTC")
        )
        part = usable.assign(
            series_id=specification.series_id,
            observation_date=usable["reference_period"],
            release_timestamp=release,
            vintage_date=vintage,
            units=specification.units,
            frequency=specification.frequency,
            seasonal_adjustment="seasonally adjusted",
            source=RTDSM_SOURCE,
            retrieved_at=retrieved,
            source_version=f"sha256:{digest}",
        )
        rows.append(part.loc[:, MACRO_COLUMNS])
    if not rows:
        return pd.DataFrame(columns=MACRO_COLUMNS)
    return validate_macro_observations(pd.concat(rows, ignore_index=True))


@dataclass(frozen=True)
class RTDSMClient:
    """Downloader for the official Philadelphia Fed vintage workbooks."""

    timeout_seconds: int = 90
    user_agent: str = "MacroCurve-Atlas/1.0 (historical research)"

    def download(self, specification: RTDSMSeries) -> bytes:
        response = requests.get(
            specification.url,
            timeout=self.timeout_seconds,
            headers={"User-Agent": self.user_agent},
        )
        response.raise_for_status()
        return response.content

    def fetch_all(
        self,
        *,
        start_vintage: str | pd.Timestamp = "1993-01-01",
        end_vintage: str | pd.Timestamp = "2024-12-31",
        raw_directory: str | Path | None = None,
        retrieved_at: datetime | pd.Timestamp | None = None,
    ) -> tuple[pd.DataFrame, list[dict[str, object]]]:
        frames: list[pd.DataFrame] = []
        manifest: list[dict[str, object]] = []
        raw_path = Path(raw_directory) if raw_directory is not None else None
        if raw_path is not None:
            raw_path.mkdir(parents=True, exist_ok=True)
        for specification in RTDSM_SERIES:
            destination = raw_path / specification.workbook if raw_path is not None else None
            content = (
                destination.read_bytes()
                if destination is not None and destination.exists() and destination.stat().st_size
                else self.download(specification)
            )
            digest = hashlib.sha256(content).hexdigest()
            if destination is not None and not destination.exists():
                destination.write_bytes(content)
            frames.append(
                parse_rtdsm_workbook(
                    content,
                    specification,
                    start_vintage=start_vintage,
                    end_vintage=end_vintage,
                    retrieved_at=retrieved_at,
                )
            )
            manifest.append(
                {
                    "name": specification.series_id,
                    "publisher": RTDSM_SOURCE,
                    "url": specification.url,
                    "sha256": digest,
                    "workbook": specification.workbook,
                }
            )
        return validate_macro_observations(pd.concat(frames, ignore_index=True)), manifest
