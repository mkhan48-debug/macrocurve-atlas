"""Join frozen source tables into auditable meeting-level research data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from macrocurve.data.schemas import (
    validate_macro_observations,
    validate_policy_events,
    validate_treasury_curve,
)
from macrocurve.features.curve import build_curve_features, curve_for_prior_close
from macrocurve.features.macro import build_macro_features
from macrocurve.research.config import LiveRunConfig
from macrocurve.research.targets import build_yield_change_targets
from macrocurve.vintage.point_in_time import (
    LeakageError,
    asof_macro_history,
    assert_snapshot_is_point_in_time,
    information_cutoff,
)


class ResearchAssemblyError(ValueError):
    """Raised when canonical data cannot produce an auditable meeting row."""


@dataclass(frozen=True)
class ResearchDataset:
    """Model-ready features plus the exact source rows behind each meeting."""

    meeting_features: pd.DataFrame
    macro_vintage_audit: pd.DataFrame
    treasury_curve_audit: pd.DataFrame
    config: LiveRunConfig

    def assert_no_leakage(self) -> None:
        """Recheck release and market-date boundaries after serialization."""

        assert_snapshot_is_point_in_time(self.macro_vintage_audit)
        if not (
            pd.to_datetime(self.meeting_features["treasury_predictor_date"])
            < pd.to_datetime(self.meeting_features["decision_date"])
        ).all():
            raise LeakageError("a Treasury predictor is not strictly before its decision date")
        if not (
            pd.to_datetime(self.meeting_features["latest_macro_release"], utc=True)
            <= pd.to_datetime(self.meeting_features["information_cutoff"], utc=True)
        ).all():
            raise LeakageError("a macro release crosses its meeting information cutoff")

    def manifest(self) -> dict[str, Any]:
        """Return compact row counts and run identity for a saved-data manifest."""

        return {
            "dataset_kind": "live_point_in_time",
            "config_fingerprint": self.config.fingerprint,
            "feature_schema_version": self.config.feature_schema_version,
            "meeting_rows": len(self.meeting_features),
            "macro_audit_rows": len(self.macro_vintage_audit),
            "treasury_audit_rows": len(self.treasury_curve_audit),
            "first_decision_date": self.meeting_features["decision_date"].min().isoformat(),
            "last_decision_date": self.meeting_features["decision_date"].max().isoformat(),
        }


def _validate_required_series(macro: pd.DataFrame, config: LiveRunConfig) -> None:
    required = set(config.series_map.values())
    available = set(macro["series_id"].astype(str).unique())
    missing = required - available
    if missing:
        raise ResearchAssemblyError(
            f"macro_observation is missing configured series: {sorted(missing)}"
        )


def assemble_research_dataset(
    macro_observations: pd.DataFrame,
    treasury_curve: pd.DataFrame,
    policy_events: pd.DataFrame,
    *,
    config: LiveRunConfig | None = None,
) -> ResearchDataset:
    """Assemble real, release-aware meeting features and observable targets.

    All inputs are validated against their canonical schemas before the first
    join. Every predictor is reconstructed at the previous-business-day cutoff.
    Yield outcomes are added only after predictors are frozen, and their
    availability dates are retained for leakage-safe model training.
    """

    live = config or LiveRunConfig.from_project_configs()
    macro = validate_macro_observations(macro_observations)
    curve = validate_treasury_curve(treasury_curve)
    events = validate_policy_events(policy_events)
    if events.empty:
        raise ResearchAssemblyError("policy_events cannot be empty")
    _validate_required_series(macro, live)

    feature_rows: list[dict[str, Any]] = []
    macro_audits: list[pd.DataFrame] = []
    curve_audits: list[pd.DataFrame] = []
    previous_decision: pd.Timestamp | None = None
    previous_action_bps: float | None = None
    for event in events.itertuples(index=False):
        decision = pd.Timestamp(event.decision_date).normalize()
        cutoff = information_cutoff(decision)
        macro_features = build_macro_features(macro, cutoff, series_map=live.series_map)
        curve_features = build_curve_features(curve, cutoff)
        macro_history = asof_macro_history(
            macro,
            cutoff,
            series_ids=live.series_map.values(),
        )
        if live.require_complete_macro_snapshot:
            observed_series = set(macro_history["series_id"].astype(str).unique())
            missing_at_cutoff = set(live.series_map.values()) - observed_series
            if missing_at_cutoff:
                raise ResearchAssemblyError(
                    f"meeting {decision.date()} has no released vintage for: "
                    f"{sorted(missing_at_cutoff)}"
                )
        macro_history = macro_history.copy()
        macro_history.insert(0, "decision_date", decision)
        macro_audits.append(macro_history)

        selected_curve = curve_for_prior_close(curve, cutoff).copy()
        if selected_curve.empty:
            raise ResearchAssemblyError(
                f"meeting {decision.date()} has no Treasury close before its cutoff"
            )
        selected_curve.insert(0, "decision_date", decision)
        selected_curve.insert(1, "information_cutoff", cutoff)
        curve_audits.append(selected_curve)

        row: dict[str, Any] = {
            "decision_date": decision,
            **macro_features.to_dict(),
            **curve_features.to_dict(),
            "days_since_previous_meeting": (
                (decision - previous_decision).days if previous_decision is not None else pd.NA
            ),
            "previous_action_bps": previous_action_bps,
            "policy_target_mid_before": float(event.target_mid_before),
            "target_action_class": event.action_class,
            "target_action_bps": float(event.action_bps),
            "policy_target_available_date": decision,
            "source_document_id": event.source_document_id,
            "evaluation_segment": live.evaluation_segment(decision),
            "dataset_kind": "live_point_in_time",
            "feature_schema_version": live.feature_schema_version,
            "live_config_fingerprint": live.fingerprint,
        }
        feature_rows.append(row)
        previous_decision = decision
        previous_action_bps = float(event.action_bps)

    features = pd.DataFrame(feature_rows)
    yield_targets = build_yield_change_targets(
        curve,
        features[["decision_date", "treasury_predictor_date"]],
        horizon_business_days=live.primary_horizon_business_days,
        maturities_months=live.target_maturities_months,
        spread_pair_months=live.spread_pair_months,
        include_decision_close=live.include_decision_close_in_horizon,
    )
    features = features.merge(
        yield_targets,
        on="decision_date",
        how="left",
        validate="one_to_one",
    )
    result = ResearchDataset(
        meeting_features=features.sort_values("decision_date").reset_index(drop=True),
        macro_vintage_audit=pd.concat(macro_audits, ignore_index=True),
        treasury_curve_audit=pd.concat(curve_audits, ignore_index=True),
        config=live,
    )
    result.assert_no_leakage()
    return result


def build_meeting_features(
    macro_observations: pd.DataFrame,
    treasury_curve: pd.DataFrame,
    policy_events: pd.DataFrame,
    *,
    config: LiveRunConfig | None = None,
) -> pd.DataFrame:
    """Convenience wrapper returning only the model-ready meeting table."""

    return assemble_research_dataset(
        macro_observations,
        treasury_curve,
        policy_events,
        config=config,
    ).meeting_features.copy()
