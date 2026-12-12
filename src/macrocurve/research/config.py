"""Configuration for a frozen, real-data research run."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from macrocurve.config import load_yaml
from macrocurve.features.macro import DEFAULT_SERIES_MAP


@dataclass(frozen=True)
class LiveRunConfig:
    """Predeclared choices used to assemble and evaluate real observations.

    The configuration is intentionally small and serializable.  Its fingerprint
    is embedded in every assembled row so a result cannot be separated from the
    horizon, series identifiers, and locked temporal split that produced it.
    """

    series_map: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_SERIES_MAP))
    primary_horizon_business_days: int = 20
    include_decision_close_in_horizon: bool = True
    target_maturities_months: tuple[int, ...] = (24, 120)
    spread_pair_months: tuple[int, int] = (24, 120)
    train_end: str = "2015-12-31"
    validation_end: str = "2021-12-31"
    test_start: str = "2022-01-01"
    test_end: str | None = None
    minimum_training_observations: int = 60
    random_seed: int = 42
    require_complete_macro_snapshot: bool = True
    feature_schema_version: str = "1.0"

    def __post_init__(self) -> None:
        mapping = dict(self.series_map)
        missing_roles = set(DEFAULT_SERIES_MAP) - set(mapping)
        if missing_roles:
            raise ValueError(f"series_map is missing roles: {sorted(missing_roles)}")
        if any(not str(value).strip() for value in mapping.values()):
            raise ValueError("series_map identifiers must be non-empty")
        object.__setattr__(self, "series_map", mapping)
        maturities = tuple(int(value) for value in self.target_maturities_months)
        if not maturities or any(value <= 0 for value in maturities):
            raise ValueError("target_maturities_months must contain positive values")
        if len(set(maturities)) != len(maturities):
            raise ValueError("target_maturities_months cannot contain duplicates")
        object.__setattr__(self, "target_maturities_months", maturities)
        spread = tuple(int(value) for value in self.spread_pair_months)
        if len(spread) != 2 or spread[0] == spread[1] or any(value <= 0 for value in spread):
            raise ValueError("spread_pair_months must contain two distinct positive maturities")
        if not set(spread).issubset(maturities):
            raise ValueError("spread maturities must also be target maturities")
        object.__setattr__(self, "spread_pair_months", spread)
        if self.primary_horizon_business_days < 1:
            raise ValueError("primary_horizon_business_days must be positive")
        if self.minimum_training_observations < 2:
            raise ValueError("minimum_training_observations must be at least two")
        split_dates = [pd.Timestamp(self.train_end), pd.Timestamp(self.validation_end)]
        if not split_dates[0] < split_dates[1] < pd.Timestamp(self.test_start):
            raise ValueError("temporal split dates must satisfy train < validation < test")
        if self.test_end is not None and pd.Timestamp(self.test_end) < pd.Timestamp(
            self.test_start
        ):
            raise ValueError("test_end may not precede test_start")

    @classmethod
    def from_project_configs(cls) -> LiveRunConfig:
        """Construct the live contract from the checked-in project YAML files."""

        series = load_yaml("series.yaml")
        model = load_yaml("model.yaml")
        evaluation = load_yaml("evaluation.yaml")
        fred = series["fred"]
        series_map = {
            "inflation": fred["cpi_all_items"]["series_id"],
            "pce_inflation": fred["core_pce_price_index"]["series_id"],
            "unemployment": fred["unemployment_rate"]["series_id"],
            "payrolls": fred["nonfarm_payrolls"]["series_id"],
            "real_gdp": fred["real_gdp"]["series_id"],
            "effective_policy_rate": fred["effective_federal_funds_rate"]["series_id"],
        }
        splits = evaluation["splits"]
        return cls(
            series_map=series_map,
            primary_horizon_business_days=int(model["regression"]["primary_horizon_business_days"]),
            train_end=str(splits["train_end"]),
            validation_end=str(splits["validation_end"]),
            test_start=str(splits["test_start"]),
            test_end=str(splits["test_end"]) if splits.get("test_end") else None,
            minimum_training_observations=int(
                evaluation["walk_forward"]["minimum_training_observations"]
            ),
            random_seed=int(model["random_seed"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> LiveRunConfig:
        """Read a flat live-run override file and validate every field."""

        with Path(path).open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
        if not isinstance(values, dict):
            raise ValueError("live run configuration must be a YAML mapping")
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["series_map"] = dict(self.series_map)
        return result

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def evaluation_segment(self, decision_date: Any) -> str:
        """Assign a date without consulting outcomes or model performance."""

        value = pd.Timestamp(decision_date)
        if value <= pd.Timestamp(self.train_end):
            return "train"
        if value <= pd.Timestamp(self.validation_end):
            return "validation"
        if value < pd.Timestamp(self.test_start):
            return "embargo"
        if self.test_end is not None and value > pd.Timestamp(self.test_end):
            return "post_test"
        return "locked_test"
