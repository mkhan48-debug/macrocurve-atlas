"""Generate the research memo and slide deck from frozen pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
NAVY = colors.HexColor("#14213D")
BLUE = colors.HexColor("#1677FF")
TEAL = colors.HexColor("#0F9F91")
AMBER = colors.HexColor("#C56B08")
INK = colors.HexColor("#1A2A40")
MUTED = colors.HexColor("#5F6F82")
LINE = colors.HexColor("#DCE4ED")
PAPER = colors.HexColor("#F7F9FC")


def _register_fonts() -> tuple[str, str]:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ]
    if all(path.exists() for path in candidates):
        pdfmetrics.registerFont(TTFont("Atlas", str(candidates[0])))
        pdfmetrics.registerFont(TTFont("AtlasBold", str(candidates[1])))
        return "Atlas", "AtlasBold"
    return "Helvetica", "Helvetica-Bold"


FONT, FONT_BOLD = _register_fonts()


def _load_metrics() -> dict[str, Any]:
    path = ROOT / "data" / "processed" / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _metric(metrics: dict[str, Any], section: str, key: str, field: str) -> str:
    value = metrics.get(section, {}).get(key, {}).get(field)
    return "n/a" if value is None else f"{float(value):.3f}"


class MemoTemplate(BaseDocTemplate):
    def __init__(self, filename: str) -> None:
        super().__init__(
            filename,
            pagesize=LETTER,
            leftMargin=0.72 * inch,
            rightMargin=0.72 * inch,
            topMargin=0.72 * inch,
            bottomMargin=0.65 * inch,
        )
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="memo")
        self.addPageTemplates(PageTemplate(id="all", frames=[frame], onPage=self._decorate))

    def _decorate(self, canv: canvas.Canvas, doc: BaseDocTemplate) -> None:
        canv.saveState()
        if doc.page > 1:
            canv.setStrokeColor(LINE)
            canv.line(0.72 * inch, 10.55 * inch, 7.78 * inch, 10.55 * inch)
            canv.setFont(FONT_BOLD, 8)
            canv.setFillColor(NAVY)
            canv.drawString(0.72 * inch, 10.68 * inch, "MACROCURVE ATLAS")
            canv.setFont(FONT, 8)
            canv.setFillColor(MUTED)
            canv.drawRightString(7.78 * inch, 0.38 * inch, f"{doc.page}")
        canv.restoreState()


def build_memo(output: Path, metrics: dict[str, Any]) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            fontName=FONT_BOLD,
            fontSize=29,
            leading=32,
            textColor=NAVY,
            spaceAfter=13,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSub",
            fontName=FONT,
            fontSize=13.5,
            leading=19,
            textColor=MUTED,
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Kicker",
            fontName=FONT_BOLD,
            fontSize=8.5,
            leading=11,
            textColor=BLUE,
            spaceAfter=8,
            uppercase=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1x", fontName=FONT_BOLD, fontSize=20, leading=24, textColor=NAVY, spaceAfter=12
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2x",
            fontName=FONT_BOLD,
            fontSize=12.5,
            leading=15,
            textColor=INK,
            spaceBefore=8,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Bodyx", fontName=FONT, fontSize=9.4, leading=14.2, textColor=INK, spaceAfter=8
        )
    )
    styles.add(
        ParagraphStyle(
            name="Smallx", fontName=FONT, fontSize=7.8, leading=11, textColor=MUTED, spaceAfter=5
        )
    )
    styles.add(
        ParagraphStyle(
            name="Quotex",
            fontName=FONT_BOLD,
            fontSize=13.5,
            leading=19,
            textColor=NAVY,
            leftIndent=13,
            borderColor=BLUE,
            borderWidth=2,
            borderPadding=(2, 0, 2, 12),
            spaceBefore=9,
            spaceAfter=13,
        )
    )
    body = styles["Bodyx"]
    story: list[Any] = []

    story.extend(
        [
            Spacer(1, 0.55 * inch),
            Paragraph("VINTAGE-AWARE FIXED-INCOME RESEARCH", styles["Kicker"]),
            Paragraph("MacroCurve Atlas", styles["CoverTitle"]),
            Paragraph(
                "A point-in-time monetary-policy and Treasury yield-curve research system",
                styles["CoverSub"],
            ),
            Spacer(1, 0.18 * inch),
            Paragraph("Research question", styles["H2x"]),
            Paragraph(
                "Does genuinely real-time macroeconomic information improve out-of-sample forecasts of policy direction and near-term Treasury-curve changes beyond yield-only and persistence baselines?",
                styles["Quotex"],
            ),
            Spacer(1, 0.12 * inch),
            Paragraph(
                "This memo documents a frozen historical run over 256 FOMC decisions from 1994 through 2024. It covers the data contract, point-in-time controls, models, locked evaluation, measured results, and limitations. It reports research evidence, not investment performance.",
                body,
            ),
            Spacer(1, 0.45 * inch),
            Paragraph("DECISION SUPPORT, NOT INVESTMENT ADVICE", styles["Kicker"]),
            Paragraph("Generated from frozen pipeline artifacts", styles["Smallx"]),
            PageBreak(),
        ]
    )

    story.extend(
        [
            Paragraph("1. The research problem", styles["H1x"]),
            Paragraph(
                "Economic data arrive with lags and are revised. A historical CPI observation can retain the same reference month while its published value changes several times. Joining an old policy meeting to today's final database can therefore give a model information that no analyst possessed at the forecast timestamp.",
                body,
            ),
            Paragraph(
                "MacroCurve Atlas makes the information boundary part of the model specification. For a meeting on date t, the default cutoff is 23:59 ET on the prior business day. A macro row can enter the snapshot only when both its release timestamp and vintage date fall on or before that cutoff. Treasury predictors use the latest market close before the decision.",
                body,
            ),
            Paragraph("Core invariant", styles["H2x"]),
            Table(
                [
                    ["Object", "Required timing condition"],
                    ["Macro release", "release_timestamp <= information_cutoff"],
                    ["Macro vintage", "vintage_date <= information_cutoff"],
                    ["Treasury predictor", "market_date < decision_date"],
                    ["Training outcome", "outcome_date < forecast_date"],
                ],
                colWidths=[1.55 * inch, 4.95 * inch],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                        ("FONTNAME", (0, 1), (-1, -1), FONT),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                ),
            ),
            Spacer(1, 10),
            Paragraph(
                "The system treats leakage prevention as a product feature. A dashboard user can inspect the reference period, release timestamp, vintage date, source version, and value behind a feature. This evidence remains attached to the forecast rather than being buried in preprocessing code.",
                body,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            Paragraph("2. Data and curve representation", styles["H1x"]),
            Paragraph(
                "The raw layer uses three auditable tables: long-form macro revisions, long-form Treasury yields by maturity, and policy events. The model-ready meeting table is generated from them. Source clients normalize FRED/ALFRED, Treasury, BLS, BEA, and Federal Reserve policy materials while preserving attribution and retrieval metadata.",
                body,
            ),
            Paragraph("Macroeconomic block", styles["H2x"]),
            Paragraph(
                "Inflation features include year-over-year growth, three-month annualized growth, and the gap from 2 percent. Labor features include unemployment level and three-month change plus one-month and three-month-average payroll changes. Growth uses the latest released GDP estimate. Each transformation operates on an as-of history, so later revisions cannot overwrite the snapshot.",
                body,
            ),
            Paragraph("Treasury block", styles["H2x"]),
            Paragraph(
                "Exact 2-year, 10-year, 2s10s, and 3m10y fields remain separate from the factor model. Missing maturities remain missing. Nelson-Siegel fitting uses only maturities marked available on the selected prior close. A deterministic decay-grid search yields level, slope, and curvature factors and records the fit error and maturity count.",
                body,
            ),
            Paragraph("Why a small factor model", styles["H2x"]),
            Paragraph(
                "The meeting sample is modest and economic regimes change. Three interpretable curve factors offer a defensible reduction in dimension without the parameter burden or opacity of a deep neural model. The design keeps raw maturities available for direct checks and ablations.",
                body,
            ),
            Paragraph("Provenance contract", styles["H2x"]),
            Paragraph(
                "Every frozen data snapshot receives a checksum manifest. Every model run records the snapshot ID, retrieval date, Git commit when available, split boundaries, feature set, hyperparameters, random seed, and metrics. API keys remain outside version control.",
                body,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            Paragraph("3. Models and evaluation", styles["H1x"]),
            Paragraph("Policy direction", styles["H2x"]),
            Paragraph(
                "The target is cut, hold, or hike, derived from the change in the policy target-range midpoint. Regularized multinomial logistic regression is the primary model. Majority and previous-action baselines reveal class imbalance and persistence. Yield-only and macro-only variants isolate incremental information. A conservative gradient-boosting model tests nonlinear interactions under the same protocol.",
                body,
            ),
            Paragraph("Yield changes", styles["H2x"]),
            Paragraph(
                "The primary horizon is 20 business days. Targets are changes in the 2-year yield, 10-year yield, and 2s10s spread in basis points. Zero-change persistence is the central baseline. Ridge is the primary model, with elastic net and gradient boosting as challengers. Split-conformal intervals use a chronological calibration tail.",
                body,
            ),
            Paragraph("Chronological protocol", styles["H2x"]),
            Paragraph(
                "For each forecast date, the evaluator selects only earlier outcomes, fits imputation and scaling inside that fold, optionally calibrates on the most recent earlier observations, generates one forecast, and advances. The default design trains through 2015, validates through 2021, and locks the test beginning in 2022.",
                body,
            ),
            Table(
                [
                    ["Task", "Headline metrics"],
                    [
                        "Policy",
                        "Balanced accuracy, macro F1, log loss, Brier score, calibration, per-class recall",
                    ],
                    ["Yield", "MAE and RMSE in bp, direction, interval coverage, interval width"],
                ],
                colWidths=[1.2 * inch, 5.3 * inch],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                        ("FONTNAME", (0, 1), (-1, -1), FONT),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.4),
                        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                ),
            ),
            PageBreak(),
        ]
    )

    classification = metrics.get("classification", {})
    regression = metrics.get("regression", {})
    policy_rows = [["Model", "Bal. acc.", "Macro F1", "Log loss", "Brier"]]
    display_names = [
        ("majority_baseline", "Majority"),
        ("previous_action_baseline", "Previous action"),
        ("yield_only_logistic", "Yield-only logit"),
        ("macro_only_logistic", "Macro-only logit"),
        ("full_logistic", "Full logit"),
        ("gradient_boosting", "Gradient boost"),
    ]
    for key, label in display_names:
        if key in classification:
            policy_rows.append(
                [
                    label,
                    _metric(metrics, "classification", key, "balanced_accuracy"),
                    _metric(metrics, "classification", key, "macro_f1"),
                    _metric(metrics, "classification", key, "log_loss"),
                    _metric(metrics, "classification", key, "brier"),
                ]
            )
    if len(policy_rows) == 1:
        policy_rows.append(["Run pipeline first", "n/a", "n/a", "n/a", "n/a"])
    regression_rows = [["Target and model", "MAE bp", "RMSE bp", "Direction", "Coverage"]]
    for key in (
        "yield_2y_change_bp:persistence",
        "yield_2y_change_bp:ridge",
        "yield_10y_change_bp:persistence",
        "yield_10y_change_bp:ridge",
    ):
        if key in regression:
            score = regression[key]
            regression_rows.append(
                [
                    key.replace("_change_bp", "").replace(":", " / "),
                    f"{score.get('mae_bp', float('nan')):.2f}",
                    f"{score.get('rmse_bp', float('nan')):.2f}",
                    f"{score.get('directional_accuracy', float('nan')):.3f}",
                    f"{score.get('interval_coverage', float('nan')):.3f}"
                    if "interval_coverage" in score
                    else "n/a",
                ]
            )
    if len(regression_rows) == 1:
        regression_rows.append(["Run pipeline first", "n/a", "n/a", "n/a", "n/a"])

    story.extend(
        [
            Paragraph("4. Frozen historical scorecard", styles["H1x"]),
            Paragraph("Locked test · 2022–2024", styles["Kicker"]),
            Paragraph(
                "The tables below come from official Federal Reserve and Treasury sources. Every forecast was generated chronologically, and the 2022–2024 test was reserved before model scoring. The policy challenger improved probability quality; the yield challengers did not robustly beat persistence.",
                body,
            ),
            Paragraph("Policy direction", styles["H2x"]),
            Table(
                policy_rows,
                colWidths=[2.1 * inch, 0.92 * inch, 0.92 * inch, 0.92 * inch, 0.82 * inch],
                repeatRows=1,
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                        ("FONTNAME", (0, 1), (-1, -1), FONT),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.7),
                        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                ),
            ),
            Spacer(1, 9),
            Paragraph("Yield changes", styles["H2x"]),
            Table(
                regression_rows,
                colWidths=[2.25 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch],
                repeatRows=1,
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                        ("FONTNAME", (0, 1), (-1, -1), FONT),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.7),
                        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                ),
            ),
            Paragraph("Interpretation", styles["H2x"]),
            Paragraph(
                "Gradient boosting achieved the strongest probabilistic policy scores, while the previous-action baseline remained slightly stronger on hard labels. For yield changes, persistence won most comparisons. The project preserves those unsuccessful challengers rather than selecting only favorable targets or regimes.",
                body,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            Paragraph("5. Research interface and audit", styles["H1x"]),
            Paragraph(
                "The Streamlit application connects six views: system overview, historical meeting snapshot, yield-curve explorer, vintage comparison, model evaluation, and audit provenance. The selected meeting always displays its information cutoff. The audit table exposes the exact source row behind each macro block and the prior Treasury close.",
                body,
            ),
            Paragraph("Automated controls", styles["H2x"]),
            Table(
                [
                    ["Control", "Purpose"],
                    ["Release alignment", "Reject a source version published after the cutoff"],
                    [
                        "Vintage leakage",
                        "Prevent later revisions from replacing the historical value",
                    ],
                    ["Prior-close selection", "Exclude same-day post-decision market information"],
                    ["Training boundary", "Require every training outcome to precede its forecast"],
                    ["Missing maturity", "Keep unavailable Treasury instruments explicit"],
                    [
                        "Probability simplex",
                        "Require nonnegative class probabilities that sum to one",
                    ],
                ],
                colWidths=[1.7 * inch, 4.8 * inch],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                        ("FONTNAME", (0, 1), (-1, -1), FONT),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                ),
            ),
            Spacer(1, 10),
            Paragraph(
                "The audit command writes a machine-readable report and fails the run when any invariant breaks. The dashboard repeats a small subset of those checks for the loaded artifact bundle, but the automated suite remains authoritative.",
                body,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            Paragraph("6. Limitations and next research steps", styles["H1x"]),
            Paragraph("Limitations", styles["H2x"]),
            Paragraph(
                "Policy meetings produce a small and imbalanced sample. Economic relationships change across low-rate, tightening, crisis, and inflationary regimes. Release timestamps sometimes require manual judgment. Treasury methodology and maturity availability change over time. Probability calibration can be noisy in short validation windows. Predictive relationships and feature importance do not establish causality.",
                body,
            ),
            Paragraph("Predeclared extensions", styles["H2x"]),
            Paragraph(
                "A live study should add a vintage-versus-final-data ablation, rolling regime slices, expectations measures, and primary policy-document features only after the MVP remains stable. Additional complexity should enter only when it improves the research question or the transparency of the result.",
                body,
            ),
            Paragraph("Conclusion", styles["H2x"]),
            Paragraph(
                "MacroCurve Atlas is valuable because it makes an old forecast accountable to the information set that existed at the time. The system can find incremental predictive value or show that a simple baseline remained stronger. Both outcomes become credible when the data timing, evaluation, uncertainty, and provenance stay visible.",
                styles["Quotex"],
            ),
            Paragraph("Reproduction", styles["H2x"]),
            Paragraph(
                "Run `uv sync --extra dev --extra artifacts`, then `uv run macrocurve all --source live`, `uv run python scripts/generate_artifacts.py`, and `uv run streamlit run app/streamlit_app.py`. Raw downloads are cached locally and every source is checksummed in the manifest.",
                body,
            ),
        ]
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    MemoTemplate(str(output)).build(story)


def _text(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    size: float,
    color=INK,
    font: str | None = None,
    max_width: float | None = None,
    leading: float | None = None,
) -> float:
    c.setFillColor(color)
    c.setFont(font or FONT, size)
    leading = leading or size * 1.28
    words = text.split()
    lines: list[str] = []
    line = ""
    if max_width is None:
        c.drawString(x, y, text)
        return y - leading
    for word in words:
        trial = f"{line} {word}".strip()
        if line and c.stringWidth(trial, font or FONT, size) > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    for value in lines:
        c.drawString(x, y, value)
        y -= leading
    return y


def _slide_base(c: canvas.Canvas, number: int, dark: bool = False) -> None:
    width, height = landscape((13.333 * inch, 7.5 * inch))
    c.setFillColor(NAVY if dark else PAPER)
    c.rect(0, 0, width, height, fill=1, stroke=0)
    if not dark:
        c.setStrokeColor(LINE)
        c.line(0.65 * inch, 0.43 * inch, 12.68 * inch, 0.43 * inch)
    c.setFont(FONT, 8)
    c.setFillColor(colors.HexColor("#AFC5DD") if dark else MUTED)
    c.drawRightString(12.68 * inch, 0.22 * inch, f"{number:02d}")


def _slide_title(
    c: canvas.Canvas, title: str, subtitle: str | None = None, dark: bool = False
) -> None:
    color = colors.white if dark else NAVY
    _text(c, title, 0.72 * inch, 6.72 * inch, 28, color, FONT_BOLD, 11.8 * inch, 32)
    if subtitle:
        _text(
            c,
            subtitle,
            0.72 * inch,
            6.08 * inch,
            13,
            colors.HexColor("#C9D8E9") if dark else MUTED,
            FONT,
            11.5 * inch,
            18,
        )


def _line_chart(
    c: canvas.Canvas,
    frame: pd.DataFrame,
    x_col: str,
    series: list[tuple[str, colors.Color, str]],
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    if frame.empty:
        return
    c.setStrokeColor(LINE)
    c.setLineWidth(0.7)
    for i in range(5):
        yy = y + i * height / 4
        c.line(x, yy, x + width, yy)
    values = pd.concat([pd.to_numeric(frame[col], errors="coerce") for col, _, _ in series])
    vmin, vmax = float(values.min()), float(values.max())
    span = vmax - vmin or 1.0
    for col, color, label in series:
        vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
        valid = np.isfinite(vals)
        if valid.sum() < 2:
            continue
        indices = np.flatnonzero(valid)
        c.setStrokeColor(color)
        c.setLineWidth(2.2)
        path = c.beginPath()
        for j, idx in enumerate(indices):
            px = x + idx / max(1, len(vals) - 1) * width
            py = y + (vals[idx] - vmin) / span * height
            if j == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        c.drawPath(path, stroke=1, fill=0)
        c.setFillColor(color)
        c.setFont(FONT_BOLD, 9)
        c.drawString(
            x + width - 1.45 * inch,
            y + height - 0.22 * inch - series.index((col, color, label)) * 0.22 * inch,
            label,
        )


def build_deck(output: Path, metrics: dict[str, Any]) -> None:
    page = landscape((13.333 * inch, 7.5 * inch))
    c = canvas.Canvas(str(output), pagesize=page)
    curves_path = ROOT / "data" / "processed" / "treasury_curve.parquet"
    vintages_path = ROOT / "data" / "processed" / "macro_vintages.parquet"
    curves = _read_table(curves_path) if curves_path.exists() else pd.DataFrame()
    vintages = _read_table(vintages_path) if vintages_path.exists() else pd.DataFrame()

    _slide_base(c, 1, dark=True)
    c.setFillColor(BLUE)
    c.rect(0.72 * inch, 6.52 * inch, 1.25 * inch, 0.08 * inch, fill=1, stroke=0)
    _text(c, "MacroCurve Atlas", 0.72 * inch, 4.85 * inch, 41, colors.white, FONT_BOLD)
    _text(
        c,
        "Vintage-aware monetary-policy and Treasury yield-curve research",
        0.72 * inch,
        4.22 * inch,
        18,
        colors.HexColor("#C9D8E9"),
        FONT,
        8.7 * inch,
        24,
    )
    _text(
        c,
        "Point-in-time data. Interpretable models. Honest out-of-sample evidence.",
        0.72 * inch,
        1.25 * inch,
        12,
        colors.HexColor("#9FB4CA"),
        FONT_BOLD,
    )
    c.showPage()

    _slide_base(c, 2)
    _slide_title(c, "Research question", "The result can favor the richer model or the baseline")
    _text(
        c,
        "Does macro information that was genuinely available before a policy decision improve forecasts of policy direction and near-term Treasury-curve changes?",
        0.85 * inch,
        5.05 * inch,
        24,
        NAVY,
        FONT_BOLD,
        11.4 * inch,
        33,
    )
    _text(
        c,
        "The comparison is against majority, previous-action, yield-only, and zero-change persistence baselines. The experiment reports uncertainty and calibration rather than a single point estimate.",
        0.85 * inch,
        2.55 * inch,
        15,
        MUTED,
        FONT,
        10.7 * inch,
        22,
    )
    c.showPage()

    _slide_base(c, 3)
    _slide_title(
        c,
        "Why vintages matter",
        "Reference period and release timestamp answer different questions",
    )
    first = pd.DataFrame()
    if not vintages.empty:
        selected = vintages.loc[vintages.get("series_id", "").eq("UNRATE")].copy()
        if not selected.empty:
            selected["reference_period"] = pd.to_datetime(selected["reference_period"])
            selected["vintage_date"] = pd.to_datetime(selected["vintage_date"])
            first_release = (
                selected.sort_values("vintage_date")
                .drop_duplicates("reference_period", keep="first")[["reference_period", "value"]]
                .rename(columns={"value": "first"})
            )
            revised = (
                selected.sort_values("vintage_date")
                .drop_duplicates("reference_period", keep="last")[["reference_period", "value"]]
                .rename(columns={"value": "revised"})
            )
            first = first_release.merge(revised, on="reference_period").tail(90)
    _line_chart(
        c,
        first,
        "reference_period",
        [("first", BLUE, "First release"), ("revised", AMBER, "Later revision")],
        0.78 * inch,
        1.2 * inch,
        7.45 * inch,
        3.95 * inch,
    )
    _text(
        c,
        "A value belongs to the historical information set only after its release. A later revision remains a separate information object.",
        8.7 * inch,
        4.7 * inch,
        17,
        NAVY,
        FONT_BOLD,
        3.7 * inch,
        24,
    )
    _text(
        c,
        "MacroCurve Atlas stores both timestamps and selects the latest eligible vintage for each reference period.",
        8.7 * inch,
        2.65 * inch,
        13,
        MUTED,
        FONT,
        3.45 * inch,
        19,
    )
    c.showPage()

    _slide_base(c, 4, dark=True)
    _slide_title(
        c, "System architecture", "One information boundary follows every observation", dark=True
    )
    labels = [
        ("Public sources", 0.75),
        ("Immutable raw tables", 3.25),
        ("Point-in-time snapshots", 5.95),
        ("Walk-forward models", 8.7),
        ("Research interface", 11.15),
    ]
    for label, xin in labels:
        c.setFillColor(colors.HexColor("#1D4B7A"))
        c.roundRect(xin * inch, 2.85 * inch, 1.55 * inch, 1.05 * inch, 8, fill=1, stroke=0)
        _text(
            c,
            label,
            xin * inch + 0.13 * inch,
            3.52 * inch,
            11.5,
            colors.white,
            FONT_BOLD,
            1.28 * inch,
            15,
        )
    c.setStrokeColor(TEAL)
    c.setLineWidth(2.2)
    for xin in (2.35, 4.95, 7.7, 10.55):
        c.line(xin * inch, 3.37 * inch, (xin + 0.58) * inch, 3.37 * inch)
        c.line((xin + 0.48) * inch, 3.46 * inch, (xin + 0.58) * inch, 3.37 * inch)
        c.line((xin + 0.48) * inch, 3.28 * inch, (xin + 0.58) * inch, 3.37 * inch)
    _text(c, "Audit trail", 5.25 * inch, 1.55 * inch, 15, colors.HexColor("#A8D7D1"), FONT_BOLD)
    _text(
        c,
        "Reference period, release timestamp, vintage date, source version, snapshot checksum",
        3.7 * inch,
        1.12 * inch,
        12,
        colors.HexColor("#C9D8E9"),
        FONT,
        6.0 * inch,
    )
    c.showPage()

    _slide_base(c, 5)
    _slide_title(
        c,
        "Yield-curve representation",
        "Published maturities remain visible beside three interpretable factors",
    )
    curve_frame = pd.DataFrame()
    if not curves.empty:
        curves["date"] = pd.to_datetime(curves["date"])
        latest = curves["date"].max()
        earlier = curves.loc[curves["date"] <= latest - pd.Timedelta(days=365), "date"].max()
        one = curves.loc[curves["date"].eq(latest), ["maturity_months", "yield_percent"]].rename(
            columns={"yield_percent": "latest"}
        )
        two = curves.loc[curves["date"].eq(earlier), ["maturity_months", "yield_percent"]].rename(
            columns={"yield_percent": "earlier"}
        )
        curve_frame = one.merge(two, on="maturity_months")
    _line_chart(
        c,
        curve_frame,
        "maturity_months",
        [("latest", BLUE, "Selected date"), ("earlier", AMBER, "One year earlier")],
        0.8 * inch,
        1.25 * inch,
        7.5 * inch,
        4.0 * inch,
    )
    _text(c, "Level", 8.8 * inch, 4.9 * inch, 17, NAVY, FONT_BOLD)
    _text(c, "Long-run height of the curve", 8.8 * inch, 4.52 * inch, 12, MUTED, FONT)
    _text(c, "Slope", 8.8 * inch, 3.65 * inch, 17, NAVY, FONT_BOLD)
    _text(c, "Short-rate loading relative to level", 8.8 * inch, 3.27 * inch, 12, MUTED, FONT)
    _text(c, "Curvature", 8.8 * inch, 2.4 * inch, 17, NAVY, FONT_BOLD)
    _text(c, "Medium-maturity hump", 8.8 * inch, 2.02 * inch, 12, MUTED, FONT)
    c.showPage()

    _slide_base(c, 6)
    _slide_title(
        c, "Policy experiment", "Every richer model competes under the same chronological folds"
    )
    rows = [
        ("Majority", "Class-frequency baseline"),
        ("Previous action", "Persistence baseline"),
        ("Yield-only logit", "Curve information"),
        ("Macro-only logit", "Inflation, labor, growth"),
        ("Full logistic", "Primary transparent model"),
        ("Gradient boost", "Nonlinear challenger"),
    ]
    y = 5.25 * inch
    for name, purpose in rows:
        c.setFillColor(BLUE if name == "Full logistic" else colors.HexColor("#E6EDF5"))
        c.circle(1.05 * inch, y + 0.07 * inch, 0.13 * inch, fill=1, stroke=0)
        _text(c, name, 1.42 * inch, y + 0.15 * inch, 15, NAVY, FONT_BOLD)
        _text(c, purpose, 4.55 * inch, y + 0.13 * inch, 13, MUTED, FONT)
        y -= 0.72 * inch
    _text(
        c,
        "Balanced accuracy, macro F1, log loss, Brier score, per-class recall, reliability",
        1.0 * inch,
        0.85 * inch,
        12.5,
        MUTED,
        FONT_BOLD,
    )
    c.showPage()

    _slide_base(c, 7, dark=True)
    _slide_title(
        c,
        "Locked chronological evaluation",
        "No random split and no global preprocessing",
        dark=True,
    )
    steps = [
        ("1", "Freeze cutoff"),
        ("2", "Select earlier outcomes"),
        ("3", "Fit preprocessing and model"),
        ("4", "Calibrate on earlier tail"),
        ("5", "Save one forecast"),
    ]
    for i, (num, label) in enumerate(steps):
        x = 0.9 * inch + i * 2.45 * inch
        c.setFillColor(TEAL)
        c.circle(x + 0.26 * inch, 3.75 * inch, 0.26 * inch, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(FONT_BOLD, 13)
        c.drawCentredString(x + 0.26 * inch, 3.69 * inch, num)
        _text(c, label, x - 0.08 * inch, 3.0 * inch, 12.5, colors.white, FONT_BOLD, 1.8 * inch, 17)
        if i < len(steps) - 1:
            c.setStrokeColor(colors.HexColor("#4E7194"))
            c.line(x + 0.58 * inch, 3.75 * inch, x + 2.12 * inch, 3.75 * inch)
    _text(
        c,
        "Train through 2015     Validation through 2021     Locked test from 2022",
        2.35 * inch,
        1.3 * inch,
        15,
        colors.HexColor("#BCD0E3"),
        FONT_BOLD,
    )
    c.showPage()

    _slide_base(c, 8)
    _slide_title(
        c,
        "Historical locked-test scorecard",
        "Official sources · point-in-time features · 2022–2024",
    )
    policy = metrics.get("classification", {}).get("gradient_boosting", {})
    ridge = metrics.get("regression", {}).get("yield_10y_change_bp:ridge", {})
    two_year = metrics.get("regression", {}).get("yield_2y_change_bp:ridge", {})
    values = [
        ("Gradient boost balanced accuracy", policy.get("balanced_accuracy"), ".3f"),
        ("Gradient boost log loss", policy.get("log_loss"), ".3f"),
        ("2Y ridge MAE", two_year.get("mae_bp"), ".1f"),
        ("10Y ridge MAE", ridge.get("mae_bp"), ".1f"),
    ]
    for idx, (label, value, fmt) in enumerate(values):
        x = 0.8 * inch + idx * 3.05 * inch
        c.setFillColor(colors.white)
        c.setStrokeColor(LINE)
        c.roundRect(x, 2.55 * inch, 2.55 * inch, 2.15 * inch, 10, fill=1, stroke=1)
        shown = "n/a" if value is None else format(float(value), fmt)
        _text(c, shown, x + 0.18 * inch, 3.95 * inch, 27, BLUE if idx < 2 else TEAL, FONT_BOLD)
        _text(c, label, x + 0.18 * inch, 3.28 * inch, 11.5, MUTED, FONT_BOLD, 2.1 * inch, 16)
    _text(
        c,
        "Policy probabilities improved; richer yield models did not robustly beat persistence.",
        1.05 * inch,
        1.35 * inch,
        13.5,
        NAVY,
        FONT_BOLD,
    )
    c.showPage()

    _slide_base(c, 9)
    _slide_title(c, "Research interface", "A forecast remains connected to the evidence behind it")
    items = [
        (
            "Meeting snapshot",
            "Information cutoff, macro state, curve factors, policy probabilities",
        ),
        ("Yield curve", "Historical maturity structure and comparison date"),
        ("Vintage comparison", "First release beside the latest stored revision"),
        ("Evaluation", "Reliability and rolling error against named baselines"),
        ("Audit provenance", "Exact series, reference period, release, vintage, source"),
    ]
    y = 5.25 * inch
    for title, desc in items:
        c.setFillColor(BLUE)
        c.rect(0.9 * inch, y - 0.05 * inch, 0.08 * inch, 0.52 * inch, fill=1, stroke=0)
        _text(c, title, 1.22 * inch, y + 0.34 * inch, 15, NAVY, FONT_BOLD)
        _text(c, desc, 4.05 * inch, y + 0.31 * inch, 12.5, MUTED, FONT, 7.8 * inch, 17)
        y -= 0.9 * inch
    c.showPage()

    _slide_base(c, 10, dark=True)
    _slide_title(
        c,
        "What the project demonstrates",
        "Research discipline matters more than a complicated model",
        dark=True,
    )
    _text(
        c,
        "A historical forecast should be judged against the information set that existed at the time.",
        0.95 * inch,
        4.85 * inch,
        26,
        colors.white,
        FONT_BOLD,
        10.8 * inch,
        34,
    )
    _text(
        c,
        "MacroCurve Atlas makes that boundary testable, compares transparent baselines, quantifies uncertainty, and documents failure when complexity does not add value.",
        0.95 * inch,
        2.75 * inch,
        16,
        colors.HexColor("#C9D8E9"),
        FONT,
        10.3 * inch,
        23,
    )
    _text(
        c,
        "Result: honest policy signal, weak 20-session yield edge, fully auditable evidence.",
        0.95 * inch,
        1.2 * inch,
        13,
        colors.HexColor("#8FD0C8"),
        FONT_BOLD,
    )
    c.save()


def main() -> None:
    metrics = _load_metrics()
    build_memo(ROOT / "reports" / "research_memo.pdf", metrics)
    build_deck(ROOT / "slides" / "macrocurve_atlas.pdf", metrics)
    print("Generated reports/research_memo.pdf and slides/macrocurve_atlas.pdf")


if __name__ == "__main__":
    main()
