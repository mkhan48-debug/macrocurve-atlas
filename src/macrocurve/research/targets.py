"""Observable, exact-maturity targets for meeting-level research."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from macrocurve.data.schemas import validate_treasury_curve


def maturity_label(months: int) -> str:
    """Return a stable feature-name label such as ``3m`` or ``10y``."""

    if months <= 0:
        raise ValueError("maturity must be positive")
    if months % 12 == 0:
        return f"{months // 12}y"
    return f"{months}m"


def spread_label(short_months: int, long_months: int) -> str:
    """Return market convention labels such as ``2s10s`` or ``3m10y``."""

    if short_months % 12 == 0 and long_months % 12 == 0:
        return f"{short_months // 12}s{long_months // 12}s"
    return f"{maturity_label(short_months)}{maturity_label(long_months)}"


def _exact_yield(curve: pd.DataFrame, curve_date: pd.Timestamp, maturity: int) -> float:
    match = curve.loc[
        (curve["date"] == curve_date)
        & (curve["maturity_months"] == maturity)
        & curve["availability_flag"],
        "yield_percent",
    ]
    return float(match.iloc[0]) if len(match) == 1 else float("nan")


def build_yield_change_targets(
    treasury_curve: pd.DataFrame,
    meetings: pd.DataFrame,
    *,
    horizon_business_days: int = 20,
    maturities_months: Sequence[int] = (24, 120),
    spread_pair_months: tuple[int, int] = (24, 120),
    include_decision_close: bool = True,
) -> pd.DataFrame:
    """Build post-decision yield changes without inventing missing maturities.

    Parameters
    ----------
    meetings:
        Must contain ``decision_date`` and ``treasury_predictor_date``. The latter
        is the exact prior-close date selected by the curve feature builder.
    horizon_business_days:
        Counted on dates actually present in the frozen Treasury table, not on a
        generic weekday calendar. With the default ``include_decision_close=True``,
        the policy-decision session is session one; otherwise counting begins on
        the next observed session.

    Returns
    -------
    A frame keyed by ``decision_date``. Yield changes are in basis points and the
    target availability date is retained for outcome-aware walk-forward fitting.
    Missing source maturities produce missing targets, never interpolation.
    """

    if horizon_business_days < 1:
        raise ValueError("horizon_business_days must be positive")
    required = {"decision_date", "treasury_predictor_date"}
    missing = required - set(meetings.columns)
    if missing:
        raise KeyError(f"meetings is missing required columns: {sorted(missing)}")
    maturities = tuple(int(value) for value in maturities_months)
    if not maturities or any(value <= 0 for value in maturities):
        raise ValueError("maturities_months must contain positive values")
    if not set(spread_pair_months).issubset(maturities):
        raise ValueError("spread_pair_months must be included in maturities_months")

    curve = validate_treasury_curve(treasury_curve)
    observed_dates = pd.DatetimeIndex(curve["date"].drop_duplicates().sort_values())
    rows: list[dict[str, object]] = []
    for meeting in meetings.itertuples(index=False):
        decision = pd.Timestamp(meeting.decision_date).normalize()
        predictor_date = pd.Timestamp(meeting.treasury_predictor_date).normalize()
        candidate_dates = observed_dates[
            observed_dates >= decision if include_decision_close else observed_dates > decision
        ]
        outcome_date = (
            pd.Timestamp(candidate_dates[horizon_business_days - 1])
            if len(candidate_dates) >= horizon_business_days
            else pd.NaT
        )
        output: dict[str, object] = {
            "decision_date": decision,
            "yield_target_date": outcome_date,
            "yield_target_available_date": outcome_date,
            "target_horizon_business_days": horizon_business_days,
        }
        target_values: dict[int, float] = {}
        for maturity in maturities:
            start = _exact_yield(curve, predictor_date, maturity)
            finish = (
                _exact_yield(curve, outcome_date, maturity)
                if not pd.isna(outcome_date)
                else float("nan")
            )
            change = (
                (finish - start) * 100 if np.isfinite(start) and np.isfinite(finish) else np.nan
            )
            target_values[maturity] = float(change)
            output[f"yield_{maturity_label(maturity)}_change_bp"] = float(change)
        short, long = spread_pair_months
        spread_change = target_values[long] - target_values[short]
        output[f"spread_{spread_label(short, long)}_change_bp"] = float(spread_change)
        target_columns = [f"yield_{maturity_label(maturity)}_change_bp" for maturity in maturities]
        target_columns.append(f"spread_{spread_label(short, long)}_change_bp")
        output["yield_targets_complete"] = bool(
            not pd.isna(outcome_date)
            and all(np.isfinite(output[column]) for column in target_columns)
        )
        rows.append(output)
    return pd.DataFrame(rows)
