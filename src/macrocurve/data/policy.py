"""Helpers for constructing canonical monetary-policy events."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from macrocurve.data.schemas import POLICY_COLUMNS, validate_policy_events


def build_policy_events(records: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Build policy events from explicitly sourced target-range records.

    Each input must include decision/meeting dates, before and after lower/upper
    bounds (in percentage points), and ``source_document_id``. Derived midpoint,
    basis-point action, and class fields are computed here to avoid hand-labeling.
    """

    rows: list[dict[str, object]] = []
    required = {
        "decision_date",
        "meeting_start_date",
        "meeting_end_date",
        "target_lower_before",
        "target_upper_before",
        "target_lower_after",
        "target_upper_after",
        "source_document_id",
    }
    for record in records:
        missing = sorted(required - set(record))
        if missing:
            raise ValueError(f"policy record is missing: {', '.join(missing)}")
        lower_before = float(record["target_lower_before"])
        upper_before = float(record["target_upper_before"])
        lower_after = float(record["target_lower_after"])
        upper_after = float(record["target_upper_after"])
        mid_before = (lower_before + upper_before) / 2
        mid_after = (lower_after + upper_after) / 2
        action_bps = (mid_after - mid_before) * 100
        action_class = "cut" if action_bps < 0 else "hike" if action_bps > 0 else "hold"
        rows.append(
            {
                **{key: record[key] for key in required},
                "target_mid_before": mid_before,
                "target_mid_after": mid_after,
                "action_bps": action_bps,
                "action_class": action_class,
            }
        )
    if not rows:
        return pd.DataFrame(columns=POLICY_COLUMNS)
    return validate_policy_events(pd.DataFrame(rows))
