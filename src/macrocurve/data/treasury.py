"""U.S. Treasury par-yield curve download and normalization."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import requests

from macrocurve.data.schemas import TREASURY_COLUMNS, validate_treasury_curve

TREASURY_SOURCE = "U.S. Department of the Treasury - Daily Treasury Par Yield Curve Rates"
TREASURY_ARCHIVE_URL = (
    "https://home.treasury.gov/system/files/276/yield-curve-rates-1990-2024.csv"
)

MATURITY_ALIASES: dict[str, float] = {
    "1 mo": 1,
    "1 month": 1,
    "1.5 mo": 1.5,
    "1.5 month": 1.5,
    "2 mo": 2,
    "2 month": 2,
    "3 mo": 3,
    "3 month": 3,
    "4 mo": 4,
    "4 month": 4,
    "6 mo": 6,
    "6 month": 6,
    "1 yr": 12,
    "1 year": 12,
    "2 yr": 24,
    "2 year": 24,
    "3 yr": 36,
    "3 year": 36,
    "5 yr": 60,
    "5 year": 60,
    "7 yr": 84,
    "7 year": 84,
    "10 yr": 120,
    "10 year": 120,
    "20 yr": 240,
    "20 year": 240,
    "30 yr": 360,
    "30 year": 360,
}


def methodology_regime(date: str | pd.Timestamp) -> str:
    """Label the documented December 2021 Treasury methodology transition."""

    day = pd.Timestamp(date).normalize()
    return "monotone_convex_spline" if day >= pd.Timestamp("2021-12-06") else "legacy_spline"


def _normalized_heading(value: object) -> str:
    return " ".join(str(value).strip().lower().replace("-", " ").split())


def parse_treasury_wide(
    frame: pd.DataFrame,
    *,
    retrieved_at: datetime | pd.Timestamp | None = None,
    source: str = TREASURY_SOURCE,
) -> pd.DataFrame:
    """Convert Treasury's wide table to the canonical long curve table.

    Missing maturities are retained as rows with ``availability_flag=False``. No
    interpolation is performed; that absence is economically meaningful.
    """

    if frame.empty:
        return pd.DataFrame(columns=TREASURY_COLUMNS)
    headings = {_normalized_heading(column): column for column in frame.columns}
    date_column = headings.get("date")
    if date_column is None:
        raise ValueError("Treasury table does not contain a Date column")
    maturity_columns = {
        MATURITY_ALIASES[key]: column for key, column in headings.items() if key in MATURITY_ALIASES
    }
    if not maturity_columns:
        raise ValueError("Treasury table contains no recognized maturity columns")

    retrieved = pd.Timestamp(retrieved_at or datetime.now(UTC))
    if retrieved.tzinfo is None:
        retrieved = retrieved.tz_localize("UTC")
    else:
        retrieved = retrieved.tz_convert("UTC")

    rows: list[dict[str, object]] = []
    for _, record in frame.iterrows():
        day = pd.to_datetime(record[date_column], errors="coerce", format="mixed")
        if pd.isna(day):
            continue
        for maturity, column in sorted(maturity_columns.items()):
            value = pd.to_numeric(record[column], errors="coerce")
            rows.append(
                {
                    "date": day,
                    "maturity_months": maturity,
                    "yield_percent": value,
                    "availability_flag": pd.notna(value),
                    "source": source,
                    "retrieved_at": retrieved,
                    "methodology_regime": methodology_regime(day),
                }
            )
    if not rows:
        return pd.DataFrame(columns=TREASURY_COLUMNS)
    return validate_treasury_curve(pd.DataFrame(rows))


@dataclass(frozen=True)
class TreasuryClient:
    """Downloader for Treasury's official HTML year tables."""

    base_url: str = (
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView"
    )
    timeout_seconds: int = 30
    user_agent: str = "MacroCurve-Atlas/1.0 (research; contact in repository)"

    def fetch_year(self, year: int) -> pd.DataFrame:
        url = f"{self.base_url}?type=daily_treasury_yield_curve&field_tdr_date_value={int(year)}"
        request = Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                html = response.read().decode("utf-8")
            tables = pd.read_html(StringIO(html))
        except Exception as exc:  # pragma: no cover - network/parser behavior
            raise RuntimeError(f"Treasury download failed for {year}: {exc}") from exc
        candidates = [
            table for table in tables if "date" in {_normalized_heading(c) for c in table.columns}
        ]
        if not candidates:
            raise RuntimeError(f"No Treasury rate table found for {year}")
        return parse_treasury_wide(candidates[0])

    def fetch_range(self, start_year: int, end_year: int) -> pd.DataFrame:
        if end_year < start_year:
            raise ValueError("end_year must be greater than or equal to start_year")
        frames = [self.fetch_year(year) for year in range(start_year, end_year + 1)]
        if not frames:
            return pd.DataFrame(columns=TREASURY_COLUMNS)
        return validate_treasury_curve(pd.concat(frames, ignore_index=True))


@dataclass(frozen=True)
class TreasuryArchiveClient:
    """Downloader for Treasury's official consolidated 1990-2024 CSV."""

    url: str = TREASURY_ARCHIVE_URL
    timeout_seconds: int = 90
    user_agent: str = "MacroCurve-Atlas/1.0 (historical research)"

    def fetch(
        self,
        *,
        start: str | pd.Timestamp = "1990-01-01",
        end: str | pd.Timestamp = "2024-12-31",
        raw_path: str | Path | None = None,
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        destination = Path(raw_path) if raw_path is not None else None
        if destination is not None and destination.exists() and destination.stat().st_size:
            content = destination.read_bytes()
        else:
            response = requests.get(
                self.url,
                timeout=self.timeout_seconds,
                headers={"User-Agent": self.user_agent},
            )
            response.raise_for_status()
            content = response.content
            if destination is not None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
        wide = pd.read_csv(StringIO(content.decode("utf-8-sig")))
        date_column = next(
            (column for column in wide.columns if _normalized_heading(column) == "date"), None
        )
        if date_column is None:
            raise ValueError("Treasury archive has no Date column")
        dates = pd.to_datetime(wide[date_column], errors="coerce", format="mixed")
        selected = wide.loc[dates.between(pd.Timestamp(start), pd.Timestamp(end))]
        curve = parse_treasury_wide(selected)
        manifest = {
            "name": "Daily Treasury Par Yield Curve Rates 1990-2024",
            "publisher": "U.S. Department of the Treasury",
            "url": self.url,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        return curve, manifest
