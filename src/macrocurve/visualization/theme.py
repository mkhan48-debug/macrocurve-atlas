"""A restrained visual language shared by the dashboard charts."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

COLORS: dict[str, str] = {
    "ink": "#14213D",
    "muted": "#607086",
    "grid": "#E4EAF1",
    "paper": "#FFFFFF",
    "canvas": "#F5F7FA",
    "navy": "#163B65",
    "blue": "#1677FF",
    "cyan": "#14B8A6",
    "amber": "#D97706",
    "red": "#D24A4A",
    "violet": "#6D5BD0",
    "slate": "#8A99AA",
    "cut": "#2563EB",
    "hold": "#7C8A9B",
    "hike": "#D97706",
}


def apply_figure_style(
    figure: go.Figure,
    *,
    title: str | None = None,
    height: int = 420,
    x_title: str | None = None,
    y_title: str | None = None,
    legend_orientation: str = "h",
) -> go.Figure:
    """Apply the Atlas chart theme without mutating callers' data."""

    title_config: dict[str, Any] | None = None
    if title:
        title_config = {
            "text": title,
            "x": 0,
            "xanchor": "left",
            "font": {"size": 18, "color": COLORS["ink"]},
        }

    figure.update_layout(
        title=title_config,
        height=height,
        margin={"l": 18, "r": 18, "t": 54 if title else 24, "b": 28},
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["paper"],
        font={"family": "Inter, ui-sans-serif, system-ui, sans-serif", "color": COLORS["ink"]},
        hoverlabel={
            "bgcolor": COLORS["ink"],
            "bordercolor": COLORS["ink"],
            "font": {"color": "#FFFFFF", "size": 12},
        },
        legend={
            "orientation": legend_orientation,
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1,
            "font": {"size": 12, "color": COLORS["muted"]},
        },
        hovermode="x unified",
    )
    figure.update_xaxes(
        title=x_title,
        showgrid=False,
        zeroline=False,
        linecolor=COLORS["grid"],
        tickfont={"color": COLORS["muted"]},
        title_font={"color": COLORS["muted"]},
    )
    figure.update_yaxes(
        title=y_title,
        showgrid=True,
        gridcolor=COLORS["grid"],
        gridwidth=1,
        zeroline=False,
        tickfont={"color": COLORS["muted"]},
        title_font={"color": COLORS["muted"]},
    )
    return figure
