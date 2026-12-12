"""Reproducibility metadata for every frozen model run."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def dataframe_fingerprint(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    """Create a stable SHA-256 fingerprint for a model-ready dataframe."""

    selected = list(columns) if columns is not None else list(frame.columns)
    missing = set(selected) - set(frame.columns)
    if missing:
        raise KeyError(f"Fingerprint columns not found: {sorted(missing)}")
    canonical = frame.loc[:, selected].copy()
    row_hash = pd.util.hash_pandas_object(canonical, index=True).values.tobytes()
    digest = hashlib.sha256()
    digest.update(json.dumps(selected, separators=(",", ":")).encode("utf-8"))
    digest.update(row_hash)
    return digest.hexdigest()


def _git_commit(repository: str | Path | None = None) -> str:
    environment_sha = os.getenv("GITHUB_SHA") or os.getenv("CI_COMMIT_SHA")
    if environment_sha:
        return environment_sha
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repository) if repository is not None else None,
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


@dataclass(frozen=True)
class ModelRunMetadata:
    """Serializable audit record matching the repository reproduction contract."""

    data_snapshot_id: str
    train_end: str
    validation_end: str | None
    test_start: str
    test_end: str
    feature_set: tuple[str, ...]
    model_name: str
    hyperparameters: Mapping[str, Any]
    random_seed: int
    metrics: Mapping[str, Any]
    git_commit: str = "unavailable"
    retrieval_date: str = field(default_factory=lambda: datetime.now(UTC).date().isoformat())
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @classmethod
    def capture(
        cls,
        *,
        data_snapshot_id: str,
        train_end: Any,
        test_start: Any,
        test_end: Any,
        feature_set: Sequence[str],
        model_name: str,
        hyperparameters: Mapping[str, Any],
        random_seed: int,
        metrics: Mapping[str, Any],
        validation_end: Any | None = None,
        repository: str | Path | None = None,
    ) -> ModelRunMetadata:
        def as_date(value: Any | None) -> str | None:
            return pd.Timestamp(value).isoformat() if value is not None else None

        return cls(
            git_commit=_git_commit(repository),
            data_snapshot_id=data_snapshot_id,
            train_end=as_date(train_end) or "",
            validation_end=as_date(validation_end),
            test_start=as_date(test_start) or "",
            test_end=as_date(test_end) or "",
            feature_set=tuple(feature_set),
            model_name=model_name,
            hyperparameters=dict(hyperparameters),
            random_seed=random_seed,
            metrics=dict(metrics),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.as_dict(), indent=indent, sort_keys=True, default=str)
