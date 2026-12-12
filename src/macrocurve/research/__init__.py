"""Real-data research dataset assembly.

This package is the boundary between frozen canonical source tables and the
model-ready meeting-level dataset.  It contains no network code: callers first
freeze source snapshots through :mod:`macrocurve.data`, then assemble features
and outcomes here under an explicit live-run configuration.
"""

from macrocurve.research.assembly import (
    ResearchDataset,
    assemble_research_dataset,
    build_meeting_features,
)
from macrocurve.research.config import LiveRunConfig
from macrocurve.research.schemas import EXPECTED_INPUT_SCHEMAS, input_schema_markdown
from macrocurve.research.targets import build_yield_change_targets

__all__ = [
    "EXPECTED_INPUT_SCHEMAS",
    "LiveRunConfig",
    "ResearchDataset",
    "assemble_research_dataset",
    "build_meeting_features",
    "build_yield_change_targets",
    "input_schema_markdown",
]
