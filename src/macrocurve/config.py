"""Project configuration and path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical project paths, rooted independently of the current directory."""

    root: Path = PROJECT_ROOT

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def metadata(self) -> Path:
        return self.root / "data" / "metadata"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    def ensure(self) -> ProjectPaths:
        for directory in (
            self.raw,
            self.interim,
            self.processed,
            self.metadata,
            self.artifacts / "models",
            self.artifacts / "figures",
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def load_yaml(name: str) -> dict[str, Any]:
    """Load one of the checked-in YAML configuration files."""

    path = PROJECT_ROOT / "configs" / name
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return data
