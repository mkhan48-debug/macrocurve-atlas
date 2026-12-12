"""Human-readable input contracts for real research assembly."""

from __future__ import annotations

from collections.abc import Mapping

from macrocurve.data.schemas import MACRO_COLUMNS, POLICY_COLUMNS, TREASURY_COLUMNS

EXPECTED_INPUT_SCHEMAS: Mapping[str, Mapping[str, str]] = {
    "macro_observation": {
        "primary_key": "series_id + reference_period + release_timestamp + vintage_date",
        "columns": ", ".join(MACRO_COLUMNS),
        "availability_rule": (
            "release_timestamp is the operative information boundary; observation_date "
            "must never be used as a release proxy"
        ),
        "units": "native source units; one row per released revision",
    },
    "treasury_curve": {
        "primary_key": "date + maturity_months",
        "columns": ", ".join(TREASURY_COLUMNS),
        "availability_rule": (
            "availability_flag must be false and yield_percent missing when a maturity "
            "did not exist; exact-maturity targets are never interpolated"
        ),
        "units": "yield_percent in percentage points, maturity_months in months",
    },
    "policy_event": {
        "primary_key": "decision_date",
        "columns": ", ".join(POLICY_COLUMNS),
        "availability_rule": (
            "source_document_id must identify an official decision document; action fields "
            "must agree with the before/after target-range midpoint"
        ),
        "units": "target bounds in percentage points and action_bps in basis points",
    },
}


def input_schema_markdown() -> str:
    """Render the canonical input contracts for notebooks and generated reports."""

    sections = ["# Real-data assembly input schemas", ""]
    for table_name, details in EXPECTED_INPUT_SCHEMAS.items():
        sections.extend(
            [
                f"## `{table_name}`",
                "",
                f"- Primary key: {details['primary_key']}",
                f"- Columns: `{details['columns']}`",
                f"- Units: {details['units']}",
                f"- Information rule: {details['availability_rule']}",
                "",
            ]
        )
    sections.extend(
        [
            "The assembler validates all three tables before constructing any feature. ",
            "A meeting row uses macro releases available by 23:59:59 ET on the previous ",
            "business day and the latest Treasury close on or before that cutoff. Yield ",
            "targets measure exact-maturity changes from that prior close to the configured ",
            "post-decision trading-session horizon.",
        ]
    )
    return "\n".join(sections)
