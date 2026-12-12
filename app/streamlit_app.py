"""MacroCurve Atlas: a point-in-time monetary-policy research interface."""

from __future__ import annotations

import sys
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_loader import DashboardData, load_dashboard_data  # noqa: E402

from macrocurve.visualization import (  # noqa: E402
    COLORS,
    curve_factor_timeline,
    policy_probability_timeline,
    reliability_diagram,
    rolling_forecast_error,
    vintage_comparison,
    yield_curve_explorer,
)
from macrocurve.visualization.theme import apply_figure_style  # noqa: E402

st.set_page_config(
    page_title="MacroCurve Atlas",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_CSS = """
<style>
  :root {
    --atlas-ink: #14213D;
    --atlas-muted: #607086;
    --atlas-line: #E4EAF1;
    --atlas-canvas: #F5F7FA;
    --atlas-blue: #1677FF;
    --atlas-navy: #163B65;
    --atlas-cyan: #0F9F91;
    --atlas-amber: #C56B08;
  }
  .stApp { background: #F5F7FA; }
  [data-testid="stHeader"] { background: rgba(245,247,250,.82); backdrop-filter: blur(10px); }
  [data-testid="stSidebar"] { border-right: 1px solid var(--atlas-line); }
  [data-testid="stSidebar"] > div:first-child { background: #F9FBFD; }
  .block-container { max-width: 1440px; padding-top: 1.6rem; padding-bottom: 3rem; }
  h1, h2, h3 { color: var(--atlas-ink); letter-spacing: -0.025em; }
  h1 { font-size: clamp(2rem, 3.2vw, 3.15rem) !important; line-height: 1.04 !important; }
  h2 { margin-top: .4rem !important; }
  p, li, label { color: var(--atlas-muted); }
  [data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--atlas-line);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 2px 8px rgba(20, 33, 61, .035);
  }
  [data-testid="stMetricLabel"] p { color: var(--atlas-muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .055em; }
  [data-testid="stMetricValue"] { color: var(--atlas-ink); letter-spacing: -.03em; }
  [data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid var(--atlas-line);
    border-radius: 16px;
    padding: 7px;
    box-shadow: 0 4px 16px rgba(20, 33, 61, .035);
  }
  [data-testid="stDataFrame"] { border: 1px solid var(--atlas-line); border-radius: 14px; overflow: hidden; }
  .atlas-kicker {
    display: inline-flex; align-items: center; gap: 8px; color: var(--atlas-blue);
    text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 750;
  }
  .atlas-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--atlas-blue); box-shadow: 0 0 0 5px rgba(22,119,255,.10); }
  .atlas-subtitle { max-width: 850px; color: var(--atlas-muted); font-size: 1.04rem; line-height: 1.62; margin-top: -.5rem; }
  .atlas-banner {
    display: flex; align-items: flex-start; gap: 12px; background: #FFF8EB; border: 1px solid #F0D29A;
    border-radius: 13px; padding: 12px 15px; margin: 8px 0 16px 0; color: #7B4A05;
  }
  .atlas-banner strong { color: #6A3F04; }
  .atlas-banner span { color: #80520D; font-size: .91rem; line-height: 1.45; }
  .atlas-panel {
    background: #FFFFFF; border: 1px solid var(--atlas-line); border-radius: 16px;
    padding: 18px 20px; min-height: 100%; box-shadow: 0 3px 14px rgba(20,33,61,.03);
  }
  .atlas-panel h4 { color: var(--atlas-ink); margin: 0 0 7px 0; font-size: 1rem; }
  .atlas-panel p { margin: 0; font-size: .9rem; line-height: 1.52; }
  .atlas-number {
    display: inline-grid; place-items: center; width: 27px; height: 27px; border-radius: 9px;
    background: #EAF3FF; color: var(--atlas-blue); font-size: .78rem; font-weight: 750; margin-bottom: 12px;
  }
  .atlas-badge {
    display: inline-block; padding: 4px 9px; border-radius: 999px; font-size: .72rem; font-weight: 700;
    color: #17613F; background: #EAF8F0; border: 1px solid #C9EBD6;
  }
  .atlas-badge.demo { color: #7B4A05; background: #FFF4D9; border-color: #EFD49A; }
  .atlas-cutoff {
    border-left: 3px solid var(--atlas-blue); background: #F0F6FF; padding: 10px 13px; border-radius: 0 10px 10px 0;
    color: #36526F; font-size: .9rem; margin: 8px 0 14px 0;
  }
  .atlas-section-note { color: var(--atlas-muted); font-size: .9rem; margin-top: -.45rem; margin-bottom: 1rem; }
  .atlas-check { border-radius: 11px; padding: 10px 12px; font-size: .86rem; font-weight: 650; }
  .atlas-check.pass { background: #EAF8F0; color: #17613F; border: 1px solid #C9EBD6; }
  .atlas-check.warn { background: #FFF7E7; color: #7B4A05; border: 1px solid #F0D29A; }
  button[data-baseweb="tab"] { font-weight: 650; }
  hr { border-color: var(--atlas-line) !important; }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}
_CHART_COUNTER = count()


@st.cache_data(show_spinner="Preparing point-in-time research artifacts…")
def get_data(repo_path: str) -> DashboardData:
    return load_dashboard_data(Path(repo_path))


def _date_label(value: object) -> str:
    return pd.Timestamp(value).strftime("%b %d, %Y")


def _safe_chart(builder: Callable[..., go.Figure], *args: Any, **kwargs: Any) -> None:
    try:
        figure = builder(*args, **kwargs)
    except (ValueError, KeyError, TypeError) as exc:
        st.info(f"This visualization is unavailable for the current artifact bundle: {exc}")
        return
    chart_key = f"{builder.__name__}-{next(_CHART_COUNTER)}"
    st.plotly_chart(figure, width="stretch", config=PLOT_CONFIG, key=chart_key)


def _section(title: str, description: str) -> None:
    st.subheader(title)
    st.markdown(f'<div class="atlas-section-note">{description}</div>', unsafe_allow_html=True)


def _architecture() -> None:
    columns = st.columns(4)
    steps = [
        (
            "01",
            "Source data",
            "Macro vintages, Treasury curves and official policy events retain provenance.",
        ),
        (
            "02",
            "Point-in-time engine",
            "Every feature is reconstructed against an explicit pre-decision cutoff.",
        ),
        (
            "03",
            "Walk-forward models",
            "Transparent baselines and regularized models train only on earlier outcomes.",
        ),
        (
            "04",
            "Research interface",
            "Forecasts, uncertainty, attribution and source records stay inspectable.",
        ),
    ]
    for column, (number, title, body) in zip(columns, steps, strict=True):
        with column:
            st.markdown(
                f'<div class="atlas-panel"><div class="atlas-number">{number}</div><h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True,
            )


def _probability_bar(row: pd.Series) -> go.Figure:
    actions = ["Cut", "Hold", "Hike"]
    probabilities = [
        float(row.get("prob_cut", np.nan)),
        float(row.get("prob_hold", np.nan)),
        float(row.get("prob_hike", np.nan)),
    ]
    figure = go.Figure(
        go.Bar(
            x=probabilities,
            y=actions,
            orientation="h",
            marker={"color": [COLORS["cut"], COLORS["hold"], COLORS["hike"]], "cornerradius": 6},
            text=[f"{value:.0%}" for value in probabilities],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    figure.update_xaxes(tickformat=".0%", range=[0, max(1.0, np.nanmax(probabilities) * 1.18)])
    figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(actions)))
    apply_figure_style(
        figure, title="Pre-decision policy probabilities", height=300, x_title="Probability"
    )
    figure.update_layout(showlegend=False, hovermode="closest")
    return figure


def _render_overview(data: DashboardData, show_methodology: bool) -> None:
    meetings = data.meetings.dropna(subset=["decision_date"])
    curves = data.curves.dropna(subset=["date"])
    start = min(
        pd.to_datetime(meetings["decision_date"]).min(), pd.to_datetime(curves["date"]).min()
    )
    end = max(pd.to_datetime(meetings["decision_date"]).max(), pd.to_datetime(curves["date"]).max())
    source_count = (
        len(data.manifest.get("sources", []))
        if isinstance(data.manifest.get("sources", []), list)
        else 0
    )
    kpis = st.columns(4)
    kpis[0].metric("Policy snapshots", f"{len(meetings):,}")
    kpis[1].metric("Curve observations", f"{len(curves):,}")
    kpis[2].metric("Research window", f"{start.year}–{end.year}")
    kpis[3].metric("Manifest sources", f"{source_count}" if source_count else "Review")

    st.write("")
    _section(
        "Research question",
        "A falsifiable experiment, not an automated trading signal.",
    )
    st.markdown(
        """
        <div class="atlas-panel">
          <h4>Does genuinely real-time macro information add predictive value?</h4>
          <p>MacroCurve Atlas tests whether inflation, labor, growth and short-rate conditions improve
          out-of-sample forecasts of policy direction and near-term Treasury-curve changes beyond
          persistence and yield-only baselines.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    _section(
        "System architecture",
        "The information timestamp remains visible from ingestion through evaluation.",
    )
    _architecture()

    st.write("")
    left, right = st.columns([1.4, 1])
    with left:
        if not data.curve_factors.empty:
            _safe_chart(curve_factor_timeline, data.curve_factors)
        else:
            latest = pd.to_datetime(curves["date"]).max()
            _safe_chart(yield_curve_explorer, curves, latest)
    with right:
        st.markdown("### Design commitments")
        st.markdown(
            """
            - Use only releases available before the stated cutoff.
            - Use the prior market close for Treasury predictors.
            - Fit preprocessing inside each chronological training window.
            - Compare every model with a simple, named baseline.
            - Report calibration, uncertainty and regime sensitivity.
            - Keep predictive interpretation separate from causality.
            """
        )
        if show_methodology:
            st.markdown(
                '<div class="atlas-cutoff"><strong>Canonical cutoff</strong><br>23:59 ET on the business day before each policy decision.</div>',
                unsafe_allow_html=True,
            )
        if data.warnings:
            with st.expander(f"Artifact notes ({len(data.warnings)})"):
                for warning in data.warnings:
                    st.write(f"• {warning}")


def _render_meeting_explorer(data: DashboardData, show_methodology: bool) -> None:
    _section(
        "Historical meeting explorer",
        "Reconstruct a decision snapshot using only information available before the selected meeting.",
    )
    meetings = data.meetings.dropna(subset=["decision_date"]).copy()
    meetings["decision_date"] = pd.to_datetime(meetings["decision_date"])
    meetings = meetings.sort_values("decision_date")
    selected = st.selectbox(
        "Policy decision",
        meetings["decision_date"].tolist(),
        index=len(meetings) - 1,
        format_func=_date_label,
        key="meeting_date",
    )
    row = meetings.loc[meetings["decision_date"].eq(pd.Timestamp(selected))].iloc[-1]
    cutoff = pd.Timestamp(row.get("information_cutoff", selected - pd.offsets.BDay(1)))
    st.markdown(
        f'<div class="atlas-cutoff"><strong>Information available as of {_date_label(cutoff)}, 23:59 ET.</strong> '
        "Any later release, revision or market close is excluded from this snapshot.</div>",
        unsafe_allow_html=True,
    )

    action = str(row.get("target_action_class", row.get("action_class", "Unavailable"))).title()
    target = row.get("target_mid_after", np.nan)
    selected_prediction = pd.DataFrame()
    if not data.policy_predictions.empty:
        prediction_dates = (
            "decision_date" if "decision_date" in data.policy_predictions.columns else "date"
        )
        selected_prediction = data.policy_predictions.loc[
            pd.to_datetime(data.policy_predictions[prediction_dates]).eq(pd.Timestamp(selected))
        ]
    cards = st.columns(4)
    cards[0].metric("Realized action", action)
    cards[1].metric(
        "Target midpoint after", f"{float(target):.2f}%" if pd.notna(target) else "Unavailable"
    )
    cards[2].metric(
        "2Y yield before meeting",
        f"{float(row['yield_2y']):.2f}%" if pd.notna(row.get("yield_2y")) else "Unavailable",
    )
    cards[3].metric(
        "2s10s spread",
        f"{float(row['spread_2s10s']) * 100:.0f} bp"
        if pd.notna(row.get("spread_2s10s"))
        else "Unavailable",
    )

    left, right = st.columns([1.05, 1.4])
    with left:
        if not selected_prediction.empty and {"prob_cut", "prob_hold", "prob_hike"}.issubset(
            selected_prediction.columns
        ):
            st.plotly_chart(
                _probability_bar(selected_prediction.iloc[-1]),
                width="stretch",
                config=PLOT_CONFIG,
                key="meeting-probability-bar",
            )
        else:
            st.info("No stored policy probabilities are available for this meeting.")
    with right:
        available_features = [
            ("Inflation YoY", "inflation_yoy", "%"),
            ("Inflation gap", "inflation_gap_2pct", " pp"),
            ("Unemployment", "unemployment_rate", "%"),
            ("Curve level", "curve_level", "%"),
            ("Curve slope", "curve_slope", ""),
            ("Curve curvature", "curve_curvature", ""),
        ]
        snapshot = []
        for label, column, suffix in available_features:
            if column in row.index and pd.notna(row[column]):
                snapshot.append({"Feature": label, "Value": f"{float(row[column]):.2f}{suffix}"})
        st.markdown("### Point-in-time feature snapshot")
        if snapshot:
            st.dataframe(pd.DataFrame(snapshot), hide_index=True, width="stretch")
        else:
            st.info("No display-ready feature columns are present in the selected artifact.")

    curve_date = cutoff
    _safe_chart(yield_curve_explorer, data.curves, curve_date)

    audit = data.audit_trail
    if not audit.empty and "decision_date" in audit.columns:
        selected_audit = audit.loc[
            pd.to_datetime(audit["decision_date"]).eq(pd.Timestamp(selected))
        ].copy()
        with st.expander(f"Inspect exact vintage records ({len(selected_audit)})", expanded=False):
            columns = [
                name
                for name in [
                    "feature",
                    "series_id",
                    "reference_period",
                    "value",
                    "release_timestamp",
                    "vintage_date",
                    "source",
                    "eligible",
                ]
                if name in selected_audit.columns
            ]
            st.dataframe(selected_audit[columns], hide_index=True, width="stretch")
    if show_methodology:
        st.caption(
            "Meeting features are a generated table. Source observations remain authoritative and auditable."
        )


def _render_curve_explorer(data: DashboardData, show_methodology: bool) -> None:
    _section(
        "Yield curve explorer",
        "Inspect the maturity structure on a historical market date and compare it with a second date.",
    )
    dates = (
        pd.to_datetime(data.curves["date"], errors="coerce")
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    if not dates:
        st.info("No yield-curve dates are available.")
        return
    controls = st.columns([1, 1, 1.35])
    selected = controls[0].selectbox(
        "Curve date", dates, index=len(dates) - 1, format_func=_date_label, key="curve_date"
    )
    compare = controls[1].checkbox("Overlay comparison date", value=True)
    comparison = None
    if compare:
        default = max(0, len(dates) - min(253, len(dates)))
        comparison = controls[2].selectbox(
            "Comparison date", dates, index=default, format_func=_date_label, key="comparison_date"
        )
    _safe_chart(yield_curve_explorer, data.curves, selected, comparison)

    selected_curve = data.curves.loc[
        pd.to_datetime(data.curves["date"]).eq(pd.Timestamp(selected))
    ].copy()
    selected_curve["maturity_months"] = pd.to_numeric(
        selected_curve["maturity_months"], errors="coerce"
    )
    selected_curve["yield_percent"] = pd.to_numeric(
        selected_curve["yield_percent"], errors="coerce"
    )
    two_year = selected_curve.loc[selected_curve["maturity_months"].eq(24), "yield_percent"]
    ten_year = selected_curve.loc[selected_curve["maturity_months"].eq(120), "yield_percent"]
    thirty_year = selected_curve.loc[selected_curve["maturity_months"].eq(360), "yield_percent"]
    metrics = st.columns(4)
    metrics[0].metric("Available maturities", f"{selected_curve['maturity_months'].nunique()}")
    metrics[1].metric("2Y", f"{two_year.iloc[-1]:.2f}%" if not two_year.empty else "Unavailable")
    metrics[2].metric("10Y", f"{ten_year.iloc[-1]:.2f}%" if not ten_year.empty else "Unavailable")
    metrics[3].metric(
        "30Y", f"{thirty_year.iloc[-1]:.2f}%" if not thirty_year.empty else "Unavailable"
    )

    if not data.curve_factors.empty:
        st.write("")
        _safe_chart(curve_factor_timeline, data.curve_factors)
    if show_methodology:
        st.info(
            "Nelson-Siegel compresses the term structure into economically interpretable level, slope and curvature factors. "
            "Missing historical maturities remain explicit; the dashboard does not silently fabricate unavailable instruments."
        )


def _render_vintage_comparison(data: DashboardData, show_methodology: bool) -> None:
    _section(
        "What was known then?",
        "Compare the first available publication with the latest stored revision for the same reference period.",
    )
    if data.vintages.empty or "series_id" not in data.vintages.columns:
        st.info("No vintage dataset is available in this artifact bundle.")
        return
    series = sorted(data.vintages["series_id"].dropna().astype(str).unique())
    selected_series = st.selectbox("Macroeconomic series", series, key="vintage_series")
    _safe_chart(vintage_comparison, data.vintages, selected_series)

    subset = data.vintages.loc[data.vintages["series_id"].astype(str).eq(selected_series)].copy()
    if "vintage_label" in subset.columns:
        subset["reference_period"] = pd.to_datetime(subset["reference_period"])
        pivot = subset.pivot_table(
            index="reference_period", columns="vintage_label", values="value", aggfunc="last"
        )
        first_columns = [column for column in pivot.columns if "first" in str(column).lower()]
        final_columns = [
            column
            for column in pivot.columns
            if any(token in str(column).lower() for token in ("latest", "final", "revised"))
        ]
        if first_columns and final_columns:
            revision = (pivot[final_columns[0]] - pivot[first_columns[0]]).dropna()
            cards = st.columns(3)
            cards[0].metric("Reference periods", f"{len(revision):,}")
            cards[1].metric("Mean absolute revision", f"{revision.abs().mean():.3f}")
            cards[2].metric("Largest absolute revision", f"{revision.abs().max():.3f}")

    if show_methodology:
        st.markdown(
            '<div class="atlas-cutoff"><strong>Why this matters</strong><br>Using today\'s revised historical database can give an old forecast information that did not exist when the forecast was made. The vintage-correct experiment prevents that hindsight.</div>',
            unsafe_allow_html=True,
        )
    with st.expander("Inspect source observations"):
        display_columns = [
            column
            for column in [
                "reference_period",
                "release_timestamp",
                "vintage_date",
                "vintage_label",
                "value",
                "source",
            ]
            if column in subset.columns
        ]
        st.dataframe(
            subset[display_columns].sort_values(display_columns[0]),
            hide_index=True,
            width="stretch",
        )


def _render_evaluation(data: DashboardData, show_methodology: bool) -> None:
    _section(
        "Out-of-sample evaluation",
        "Chronological forecasts are compared with transparent baselines; no random train/test split is used.",
    )
    task = st.radio(
        "Experiment", ["Policy direction", "Yield change"], horizontal=True, key="evaluation_task"
    )
    if task == "Policy direction":
        if data.policy_predictions.empty:
            st.info("No policy prediction artifact is available.")
        else:
            left, right = st.columns([1.45, 1])
            with left:
                _safe_chart(policy_probability_timeline, data.policy_predictions)
            with right:
                _safe_chart(reliability_diagram, data.policy_predictions)
    else:
        if data.yield_forecasts.empty:
            st.info("No yield forecast artifact is available.")
        else:
            targets = (
                sorted(data.yield_forecasts["target"].dropna().astype(str).unique())
                if "target" in data.yield_forecasts.columns
                else []
            )
            selected_target = (
                st.selectbox("Forecast target", targets, key="forecast_target") if targets else None
            )
            frame = data.yield_forecasts
            if selected_target is not None:
                frame = frame.loc[frame["target"].astype(str).eq(selected_target)]
            window = st.slider("Rolling error window", min_value=6, max_value=24, value=12, step=1)
            _safe_chart(rolling_forecast_error, frame, window=window)

    if not data.metrics.empty:
        st.markdown("### Frozen-run metric table")
        metrics = data.metrics.copy()
        if "task" in metrics.columns:
            expected = "policy" if task == "Policy direction" else "yield"
            metrics = metrics.loc[metrics["task"].astype(str).str.lower().eq(expected)]
        if {"model", "metric", "value"}.issubset(metrics.columns):
            table = metrics.pivot_table(
                index="model", columns="metric", values="value", aggfunc="last"
            )
            st.dataframe(table.style.format(precision=3), width="stretch")
        else:
            st.dataframe(metrics, hide_index=True, width="stretch")

    if show_methodology:
        st.caption(
            "Probability calibration must use validation data only. Regression intervals are judged by both empirical coverage and width. "
            "A more complex model is retained only when it earns its complexity out of sample."
        )


def _check_card(label: str, passed: bool, detail: str) -> None:
    status = "Pass" if passed else "Review"
    css_class = "pass" if passed else "warn"
    st.markdown(
        f'<div class="atlas-check {css_class}">{status} · {label}<br><span style="font-weight:400">{detail}</span></div>',
        unsafe_allow_html=True,
    )


def _render_audit(data: DashboardData, show_methodology: bool) -> None:
    _section(
        "Audit and provenance",
        "Trace every feature back to its reference period, release timestamp, vintage and source.",
    )
    audit = data.audit_trail.copy()
    audit_ok = False
    if not audit.empty and {"release_timestamp", "information_cutoff"}.issubset(audit.columns):
        release = pd.to_datetime(audit["release_timestamp"], errors="coerce")
        cutoff = pd.to_datetime(audit["information_cutoff"], errors="coerce")
        audit_ok = bool(
            (release.dropna().index.equals(cutoff.dropna().index))
            and (release <= cutoff).fillna(False).all()
        )
    probability_ok = False
    if {"prob_cut", "prob_hold", "prob_hike"}.issubset(data.policy_predictions.columns):
        sums = (
            data.policy_predictions[["prob_cut", "prob_hold", "prob_hike"]]
            .apply(pd.to_numeric, errors="coerce")
            .sum(axis=1)
        )
        probability_ok = bool(np.allclose(sums.dropna(), 1.0, atol=1e-6))
    provenance_ok = bool(data.manifest and data.manifest.get("sources"))
    cutoff_ok = bool(data.meetings["information_cutoff"].notna().all())

    columns = st.columns(4)
    with columns[0]:
        _check_card(
            "Release alignment",
            audit_ok,
            "No stored release is later than its forecast cutoff."
            if audit_ok
            else "Audit records are absent or need review.",
        )
    with columns[1]:
        _check_card(
            "Probability simplex",
            probability_ok,
            "Class probabilities sum to one."
            if probability_ok
            else "Predictions are absent or malformed.",
        )
    with columns[2]:
        _check_card(
            "Source manifest",
            provenance_ok,
            "Source identifiers are recorded."
            if provenance_ok
            else "Manifest sources need review.",
        )
    with columns[3]:
        _check_card(
            "Meeting cutoff",
            cutoff_ok,
            "Every meeting states its information cutoff."
            if cutoff_ok
            else "One or more cutoffs are missing.",
        )

    st.write("")
    if not audit.empty:
        dates = (
            sorted(pd.to_datetime(audit["decision_date"]).dropna().unique())
            if "decision_date" in audit.columns
            else []
        )
        if dates:
            selected = st.selectbox(
                "Audit a meeting",
                dates,
                index=len(dates) - 1,
                format_func=_date_label,
                key="audit_date",
            )
            audit = audit.loc[pd.to_datetime(audit["decision_date"]).eq(pd.Timestamp(selected))]
        display_columns = [
            column
            for column in [
                "feature",
                "series_id",
                "reference_period",
                "value",
                "release_timestamp",
                "vintage_date",
                "information_cutoff",
                "source",
                "source_version",
                "eligible",
            ]
            if column in audit.columns
        ]
        st.dataframe(audit[display_columns], hide_index=True, width="stretch")
        st.download_button(
            "Download visible audit records",
            data=audit[display_columns].to_csv(index=False).encode("utf-8"),
            file_name="macrocurve_audit_records.csv",
            mime="text/csv",
        )
    else:
        st.info("No row-level audit trail is present in this artifact bundle.")

    dictionary_tab, manifest_tab = st.tabs(["Data dictionary", "Snapshot manifest"])
    with dictionary_tab:
        if data.data_dictionary.empty:
            st.info("No data dictionary artifact is available.")
        else:
            st.dataframe(data.data_dictionary, hide_index=True, width="stretch")
    with manifest_tab:
        if data.manifest:
            st.json(data.manifest, expanded=True)
        else:
            st.info("No source manifest artifact is available.")
    if show_methodology:
        st.caption(
            "Passing dashboard checks are evidence about loaded artifacts, not a substitute for the automated test suite."
        )


data = get_data(str(REPO_ROOT))

st.markdown(
    '<div class="atlas-kicker"><span class="atlas-dot"></span>Vintage-aware policy research</div>',
    unsafe_allow_html=True,
)
st.title("MacroCurve Atlas")
st.markdown(
    '<p class="atlas-subtitle">Reconstruct what was knowable before a policy decision, compress the Treasury curve into interpretable factors, and evaluate forecasts without letting the future leak into the past.</p>',
    unsafe_allow_html=True,
)

if data.is_demo:
    st.markdown(
        '<div class="atlas-banner"><strong>Illustrative demo</strong><span>This session uses synthetic data. It validates the workflow and interface only; do not cite its dates, probabilities, metrics or apparent performance as empirical results.</span></div>',
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.markdown("## Research controls")
    badge_class = "demo" if data.is_demo else ""
    st.markdown(
        f'<span class="atlas-badge {badge_class}">{data.mode}</span>', unsafe_allow_html=True
    )
    st.write("")
    show_methodology = st.checkbox("Show methodology notes", value=True)
    st.markdown("---")
    st.markdown("**Information contract**")
    st.caption("Inputs must have been public by 23:59 ET on the business day before the decision.")
    st.markdown("**Intended use**")
    st.caption(
        "Research and policy-memo support. Not an automated investment or policy decision system."
    )
    if data.manifest.get("snapshot_id"):
        st.markdown("**Snapshot**")
        st.code(str(data.manifest["snapshot_id"]), language=None)

overview, meeting, curve, vintage, evaluation, audit = st.tabs(
    [
        "Overview",
        "Meeting explorer",
        "Yield curve",
        "Vintage comparison",
        "Evaluation",
        "Audit & provenance",
    ]
)
with overview:
    _render_overview(data, show_methodology)
with meeting:
    _render_meeting_explorer(data, show_methodology)
with curve:
    _render_curve_explorer(data, show_methodology)
with vintage:
    _render_vintage_comparison(data, show_methodology)
with evaluation:
    _render_evaluation(data, show_methodology)
with audit:
    _render_audit(data, show_methodology)

st.markdown("---")
st.caption(
    "MacroCurve Atlas · decision support, not investment advice · every displayed result should be traceable to a frozen run"
)
