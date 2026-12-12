"""Minimal BEA API adapter for metadata-driven national-accounts queries."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class BEAClient:
    api_key: str | None = None
    endpoint: str = "https://apps.bea.gov/api/data"
    timeout_seconds: int = 30
    user_agent: str = "MacroCurve-Atlas/1.0 (research; contact in repository)"

    @property
    def resolved_api_key(self) -> str:
        key = self.api_key or os.getenv("BEA_API_KEY")
        if not key:
            raise RuntimeError("BEA_API_KEY is required for BEA API requests")
        return key

    def query(self, method: str, **parameters: Any) -> dict[str, Any]:
        """Run a BEA request; callers discover datasets/tables through metadata methods."""

        params = {
            "UserID": self.resolved_api_key,
            "method": method,
            "ResultFormat": "JSON",
            **parameters,
        }
        request = Request(
            f"{self.endpoint}?{urlencode(params)}",
            headers={"User-Agent": self.user_agent},
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                payload = json.load(response)
        except Exception as exc:  # pragma: no cover - network behavior
            raise RuntimeError(f"BEA request failed: {exc}") from exc
        api = payload.get("BEAAPI", {})
        if "Error" in api:
            raise RuntimeError(f"BEA request failed: {api['Error']}")
        return payload

    def datasets(self) -> dict[str, Any]:
        return self.query("GETDATASETLIST")

    def parameters(self, dataset_name: str) -> dict[str, Any]:
        return self.query("GETPARAMETERLIST", DatasetName=dataset_name)
