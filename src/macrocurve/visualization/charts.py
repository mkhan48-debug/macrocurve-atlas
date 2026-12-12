"""Plotly figures used by the Streamlit research interface."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from macrocurve.visualization.theme import COLORS, apply_figure_style

MATURITY_LABELS: dict[int, str] = {
    1: "1M",
    2: "2M",
    3: "3M",
    4: "4M",
    6: "6M",
    12: "1Y",
    24: "2Y",
    36: "3Y",
    60: "5Y",
    84: "7Y",
    120: "10Y",
    240: "20Y",
    360: "30Y",
}


def _date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%b %d, %Y")


def _nearest_date(frame: pd.DataFrame, requested: object, column: str = "date") -> pd.Timestamp:
    dates = pd.to_datetime(frame[column]).dropna().drop_duplicates().sort_values()
    if dates.empty:
        raise ValueError("No valid dates are available for this chart.")
    requested_ts = pd.Timestamp(requested)
    index = int(np.argmin(np.abs(dates.to_numpy() - requested_ts.to_datetime64())))
    return pd.Timestamp(dates.iloc[index])


def yield_curve_explorer(
    curves: pd.DataFrame,
    selected_date: object,
    comparison_date: object | None = None,
) -> go.Figure:
    """Plot one or two term structures, resolving non-market dates safely."""

    required = {"date", "maturity_months", "yield_percent"}
    missing = required.difference(curves.columns)
    if missing:
        raise ValueError(f"Yield curve data are missing columns: {sorted(missing)}")

    data = curves.loc[:, list(required)].copy()
    data["date"] = pd.to_datetime(data["date"])
    data["maturity_months"] = pd.to_numeric(data["maturity_months"], errors="coerce")
    data["yield_percent"] = pd.to_numeric(data["yield_percent"], errors="coerce")
    data = data.dropna().sort_values(["date", "maturity_months"])

    primary = _nearest_date(data, selected_date)
    dates: list[pd.Timestamp] = [primary]
    if comparison_date is not None:
        comparison = _nearest_date(data, comparison_date)
        if comparison != primary:
            dates.append(comparison)

    figure = go.Figure()
    colors = [COLORS["blue"], COLORS["amber"]]
    for date, color in zip(dates, colors, strict=False):
        curve = data.loc[data["date"].eq(date)].sort_values("maturity_months")
        labels = [
            MATURITY_LABELS.get(int(value), f"{int(value)}M") for value in curve["maturity_months"]
        ]
        figure.add_trace(
            go.Scatter(
                x=curve["maturity_months"],
                y=curve["yield_percent"],
                mode="lines+markers",
                name=_date_text(date),
                line={"color": color, "width": 3, "shape": "spline", "smoothing": 0.45},
                marker={
                    "size": 8,
                    "color": COLORS["paper"],
                    "line": {"color": color, "width": 2.5},
                },
                customdata=np.asarray(labels).reshape(-1, 1),
                hovertemplate="%{customdata[0]}<br>%{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )

    all_months = sorted(data.loc[data["date"].isin(dates), "maturity_months"].unique())
    figure.update_xaxes(
        tickmode="array",
        tickvals=all_months,
        ticktext=[MATURITY_LABELS.get(int(value), f"{int(value)}M") for value in all_months],
    )
    return apply_figure_style(
        figure,
        title="Treasury par-yield curve",
        x_title="Maturity",
        y_title="Yield (%)",
        height=455,
    )


def curve_factor_timeline(
    factors: pd.DataFrame,
    *,
    selected_factors: Iterable[str] = ("level", "slope", "curvature"),
) -> go.Figure:
    """Show interpretable curve factors on aligned subplots."""

    if "date" not in factors.columns:
        raise ValueError("Curve-factor data require a date column.")
    selected = [name for name in selected_factors if name in factors.columns]
    if not selected:
        raise ValueError("No requested curve-factor columns are available.")

    palette = {"level": COLORS["blue"], "slope": COLORS["amber"], "curvature": COLORS["violet"]}
    figure = make_subplots(rows=len(selected), cols=1, shared_xaxes=True, vertical_spacing=0.08)
    dates = pd.to_datetime(factors["date"])
    for row, factor in enumerate(selected, start=1):
        figure.add_trace(
            go.Scatter(
                x=dates,
                y=pd.to_numeric(factors[factor], errors="coerce"),
                mode="lines",
                name=factor.title(),
                line={"color": palette.get(factor, COLORS["slate"]), "width": 2},
                hovertemplate=f"{factor.title()}: %{{y:.3f}}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        figure.update_yaxes(title=factor.title(), row=row, col=1)
    apply_figure_style(figure, title="Nelson-Siegel factor history", height=520)
    figure.update_layout(showlegend=False)
    return figure


def vintage_comparison(vintages: pd.DataFrame, series_id: str) -> go.Figure:
    """Compare the first available release with the latest stored revision."""

    required = {"series_id", "reference_period", "value"}
    missing = required.difference(vintages.columns)
    if missing:
        raise ValueError(f"Vintage data are missing columns: {sorted(missing)}")
    data = vintages.loc[vintages["series_id"].astype(str).eq(str(series_id))].copy()
    if data.empty:
        raise ValueError(f"No vintages are available for {series_id}.")
    data["reference_period"] = pd.to_datetime(data["reference_period"])
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    if "vintage_label" in data.columns:
        label = data["vintage_label"].astype(str).str.lower()
        first = data.loc[label.str.contains("first")].sort_values("reference_period")
        final = data.loc[label.str.contains("final|latest|revised")].sort_values("reference_period")
    elif "vintage_date" in data.columns:
        data["vintage_date"] = pd.to_datetime(data["vintage_date"])
        ordered = data.sort_values(["reference_period", "vintage_date"])
        first = ordered.groupby("reference_period", as_index=False).first()
        final = ordered.groupby("reference_period", as_index=False).last()
    else:
        raise ValueError("Vintage data need vintage_label or vintage_date to identify revisions.")

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=final["reference_period"],
            y=final["value"],
            mode="lines",
            name="Latest stored revision",
            line={"color": COLORS["slate"], "width": 2, "dash": "dot"},
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}<extra>Latest stored revision</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=first["reference_period"],
            y=first["value"],
            mode="lines+markers",
            name="First available release",
            line={"color": COLORS["blue"], "width": 2.5},
            marker={"size": 5},
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}<extra>First available release</extra>",
        )
    )
    return apply_figure_style(
        figure,
        title=f"What was known then? · {series_id}",
        x_title="Reference period",
        y_title="Reported value",
        height=455,
    )


def policy_probability_timeline(predictions: pd.DataFrame) -> go.Figure:
    """Plot class probabilities and annotate the realized policy action."""

    date_col = "decision_date" if "decision_date" in predictions.columns else "date"
    required = {date_col, "prob_cut", "prob_hold", "prob_hike"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Policy predictions are missing columns: {sorted(missing)}")
    data = predictions.copy().sort_values(date_col)
    dates = pd.to_datetime(data[date_col])
    figure = go.Figure()
    for action in ("cut", "hold", "hike"):
        figure.add_trace(
            go.Scatter(
                x=dates,
                y=pd.to_numeric(data[f"prob_{action}"], errors="coerce"),
                mode="lines",
                stackgroup="probabilities",
                groupnorm="",
                name=action.title(),
                line={"color": COLORS[action], "width": 1.5},
                hovertemplate=f"{action.title()}: %{{y:.0%}}<extra></extra>",
            )
        )
    if "actual_class" in data.columns:
        realized = data["actual_class"].astype(str).str.lower()
        figure.add_trace(
            go.Scatter(
                x=dates,
                y=np.ones(len(data)) * 1.035,
                mode="markers",
                name="Realized action",
                marker={
                    "symbol": "line-ns-open",
                    "size": 11,
                    "color": [COLORS.get(value, COLORS["ink"]) for value in realized],
                    "line": {"width": 2},
                },
                customdata=realized.str.title(),
                hovertemplate="Realized: %{customdata}<extra></extra>",
            )
        )
    figure.update_yaxes(tickformat=".0%", range=[0, 1.08])
    return apply_figure_style(
        figure,
        title="Policy probabilities through time",
        x_title="Decision date",
        y_title="Assigned probability",
        height=455,
    )


def reliability_diagram(predictions: pd.DataFrame, *, bins: int = 8) -> go.Figure:
    """One-vs-rest reliability curves for multiclass probabilities."""

    if "actual_class" not in predictions.columns:
        raise ValueError("Reliability analysis requires actual_class.")
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": COLORS["slate"], "width": 1.5, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    actual = predictions["actual_class"].astype(str).str.lower()
    edges = np.linspace(0, 1, bins + 1)
    for action in ("cut", "hold", "hike"):
        column = f"prob_{action}"
        if column not in predictions.columns:
            continue
        probability = pd.to_numeric(predictions[column], errors="coerce")
        valid = probability.notna()
        frame = pd.DataFrame(
            {"probability": probability[valid], "observed": actual[valid].eq(action).astype(float)}
        )
        frame["bin"] = pd.cut(
            frame["probability"], bins=edges, include_lowest=True, duplicates="drop"
        )
        summary = frame.groupby("bin", observed=True).agg(
            predicted=("probability", "mean"),
            observed=("observed", "mean"),
            count=("observed", "size"),
        )
        if summary.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=summary["predicted"],
                y=summary["observed"],
                mode="lines+markers",
                name=action.title(),
                line={"color": COLORS[action], "width": 2},
                marker={"size": np.clip(4 + np.sqrt(summary["count"]) * 1.8, 6, 16)},
                customdata=summary["count"],
                hovertemplate="Mean prediction: %{x:.0%}<br>Observed: %{y:.0%}<br>n=%{customdata}<extra></extra>",
            )
        )
    figure.update_xaxes(tickformat=".0%", range=[0, 1])
    figure.update_yaxes(tickformat=".0%", range=[0, 1])
    return apply_figure_style(
        figure,
        title="Probability reliability",
        x_title="Mean predicted probability",
        y_title="Observed frequency",
        height=455,
    )


def rolling_forecast_error(forecasts: pd.DataFrame, *, window: int = 12) -> go.Figure:
    """Compare rolling absolute forecast error against persistence."""

    date_col = "forecast_date" if "forecast_date" in forecasts.columns else "date"
    required = {date_col, "actual_change_bp", "prediction_bp", "baseline_bp"}
    missing = required.difference(forecasts.columns)
    if missing:
        raise ValueError(f"Yield forecasts are missing columns: {sorted(missing)}")
    data = forecasts.copy().sort_values(date_col)
    data[date_col] = pd.to_datetime(data[date_col])
    min_periods = max(3, min(window, window // 2))
    data["model_mae"] = (
        (
            pd.to_numeric(data["actual_change_bp"], errors="coerce")
            - pd.to_numeric(data["prediction_bp"], errors="coerce")
        )
        .abs()
        .rolling(window, min_periods=min_periods)
        .mean()
    )
    data["baseline_mae"] = (
        (
            pd.to_numeric(data["actual_change_bp"], errors="coerce")
            - pd.to_numeric(data["baseline_bp"], errors="coerce")
        )
        .abs()
        .rolling(window, min_periods=min_periods)
        .mean()
    )
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=data[date_col],
            y=data["baseline_mae"],
            mode="lines",
            name="Persistence",
            line={"color": COLORS["slate"], "width": 2, "dash": "dot"},
            hovertemplate="%{y:.1f} bp<extra>Persistence</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=data[date_col],
            y=data["model_mae"],
            mode="lines",
            name="Primary model",
            line={"color": COLORS["blue"], "width": 2.5},
            hovertemplate="%{y:.1f} bp<extra>Primary model</extra>",
        )
    )
    return apply_figure_style(
        figure,
        title=f"Rolling forecast error · {window}-observation MAE",
        x_title="Forecast date",
        y_title="MAE (basis points)",
        height=455,
    )
