# MacroCurve Atlas

**A vintage-aware monetary-policy and Treasury yield-curve research system**

![MacroCurve Atlas research system](docs/assets/macrocurve-atlas-hero.png)

MacroCurve Atlas reconstructs what an analyst could actually have known before an FOMC
decision, fits interpretable yield-curve factors, and evaluates policy-direction and
post-meeting yield forecasts in strictly chronological folds.

This is a real historical research project—not a dashboard mockup. The checked-in frozen run
uses official Federal Reserve and U.S. Treasury sources, 256 policy decisions from 1994–2024,
21,268 macro-vintage rows, and 104,078 observed Treasury date/maturity pairs.

> Research software, not an investment system. Results are descriptive and predictive, not
> causal, and no output is a recommendation to trade or make a policy decision.

## Result at a glance

The test period was locked in advance at 2022–2024. Models were refit at every meeting using
only outcomes observable before that forecast date.

| Policy model | Balanced accuracy | Macro F1 | Log loss | Brier |
|---|---:|---:|---:|---:|
| Previous-action baseline | **0.762** | **0.793** | 7.196 | 0.417 |
| Gradient boosting | 0.731 | 0.731 | **0.704** | **0.385** |
| Majority baseline | 0.333 | 0.196 | 1.186 | 0.742 |
| Full regularized logistic | 0.364 | 0.258 | 3.939 | 0.721 |

The nonlinear model delivered the best probabilistic score, while the previous-action
baseline remained slightly stronger on hard class labels. That is economically plausible:
policy actions cluster in tightening and easing regimes, but a deterministic persistence rule
is badly overconfident at turning points.

| 20-session target | Persistence MAE | Best model MAE | Finding |
|---|---:|---:|---|
| 2-year yield | 30.91 bp | 30.67 bp, ridge | Marginal improvement |
| 10-year yield | **30.78 bp** | 31.30 bp, ridge | Persistence won |
| 2s10s spread | **13.70 bp** | 15.45 bp, gradient boosting | Persistence won |

The yield result is intentionally not dressed up: the richer feature set did not produce a
robust 20-session edge. Documenting that negative result is part of the project.

## What makes it vintage-aware

Historical macro databases are revised. Joining an old meeting to today's final values gives
a model information that did not exist at the time. MacroCurve Atlas instead stores each
reference period alongside its vintage and release boundary, then rebuilds the information set
at 23:59:59 ET on the previous business day.

```text
macro release timestamp <= information cutoff
Treasury predictor date   < policy decision date
training outcome date     < forecast date
yield outcome date        >= decision date
```

The live audit passes all nine source, chronology, outcome-availability, and probability
checks across 1,715,283 row-level source-to-meeting records.

## Official sources

- [Philadelphia Fed Real-Time Data Set for Macroeconomists](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history): historical CPI, unemployment, payroll, core PCE, and real GDP vintages.
- [Federal Reserve FOMC historical materials](https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm): scheduled meetings, intermeeting decisions, and source documents.
- [Federal Reserve FOMC calendars](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm): recent policy statements and decision dates.
- [FRED federal-funds series](https://fred.stlouisfed.org/): effective rate and target/range history.
- [U.S. Treasury interest-rate archive](https://home.treasury.gov/interest-rates-data-csv-archive/): daily par-yield curves from 1990–2024.

Every downloaded file is retained in the local raw layer and identified by URL and SHA-256 in
`data/metadata/source_manifest.json`.

## Architecture

```mermaid
flowchart LR
    A[Official source files] --> B[Immutable raw snapshots]
    B --> C[Canonical revision and curve schemas]
    C --> D[Point-in-time meeting builder]
    D --> E[Macro and Nelson-Siegel features]
    E --> F[Expanding-window models]
    F --> G[Locked metrics and uncertainty]
    D --> H[Row-level leakage audit]
    G --> I[Streamlit research dashboard]
    H --> I
```

The curve layer preserves missing historical maturities instead of interpolating them into
existence. Nelson-Siegel level, slope, and curvature are fitted only from maturities actually
available on that date.

## Reproduce the real run

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. No API credential is needed for
the primary historical path.

```bash
git clone https://github.com/mkhan48-debug/macrocurve-atlas.git
cd macrocurve-atlas
uv sync --extra dev --extra artifacts

# Downloads/fixes source snapshots, builds features, trains, evaluates, and audits.
uv run macrocurve all --source live

# Interactive research interface.
uv run streamlit run app/streamlit_app.py
```

Individual stages are restartable and reuse frozen raw downloads:

```bash
uv run macrocurve data --source live
uv run macrocurve features --source live
uv run macrocurve train --source live
uv run macrocurve evaluate --source live
uv run macrocurve audit --source live
```

A deterministic synthetic mode remains available for offline software testing:

```bash
uv run macrocurve all --source demo
```

Synthetic artifacts are labeled and are never used for the historical claims above.

## Experiments

### Policy direction

The target is `cut`, `hold`, or `hike`, defined from the change in the federal-funds
target/range midpoint. The comparison includes:

1. majority and previous-action baselines;
2. yield-only and macro-only regularized multinomial logistic models;
3. a combined logistic model;
4. a deliberately small gradient-boosting challenger.

Metrics include balanced accuracy, macro F1, log loss, multiclass Brier score, per-class
recall, confusion matrices, reliability, and expected calibration error.

### Yield-curve response

The targets are exact-maturity changes in the 2-year yield, 10-year yield, and 2s10s spread
over 20 observed Treasury sessions. Ridge, elastic net, and gradient boosting are compared
with a zero-change persistence forecast. Split-conformal intervals use only an earlier
calibration window.

### Temporal design

- Train: through 2015
- Validation: 2016–2021
- Locked test: 2022–2024
- Window: expanding, refit at each decision
- Primary meeting cutoff: prior business day, 23:59:59 ET
- Regression labels enter training only after their 20-session outcome date

## Repository map

```text
configs/                     series, model, and evaluation contracts
src/macrocurve/data/         RTDSM, FOMC, FRED/ALFRED, BLS, BEA, Treasury adapters
src/macrocurve/vintage/      point-in-time reconstruction and leakage assertions
src/macrocurve/features/     macro transforms and Nelson-Siegel curve factors
src/macrocurve/research/     real meeting assembly and exact-maturity targets
src/macrocurve/models/       transparent baselines and challenger models
src/macrocurve/evaluation/   walk-forward engine, metrics, calibration, metadata
app/                         Streamlit research interface
tests/                       35 source, vintage, feature, model, and leakage tests
notebooks/                   reproducible audits and model analyses
reports/                     memo, model card, and data dictionary
slides/                      ten-slide research presentation
```

## Quality gates

```bash
uv run ruff check .
uv run pytest --cov=macrocurve --cov-report=term-missing
uv run macrocurve audit --source live
```

Verified December 11, 2026:

- 35/35 automated tests passed;
- static analysis passed;
- 9/9 live leakage/provenance checks passed;
- Streamlit application harness reported zero exceptions;
- memo and presentation PDFs were rendered and visually inspected.

## Limitations

- The locked policy sample contains only 24 decisions; class metrics have wide uncertainty.
- RTDSM quarterly vintages are conservatively assigned to mid-quarter and monthly vintages to
  day 15, matching the source's vintage convention rather than claiming exact intraday timing.
- The final December 2024 yield response is left missing because its 20-session horizon extends
  past the frozen Treasury archive.
- Monetary-policy relationships change across zero-rate, crisis, tightening, and inflationary
  regimes.
- Good prediction does not establish a causal mechanism.

## Portfolio summary

> Built a production-style, vintage-aware monetary-policy and yield-curve research platform
> over 256 FOMC decisions and 104k official Treasury observations. Implemented real-time macro
> reconstruction, Nelson-Siegel factors, leakage-safe expanding-window evaluation, calibrated
> policy probabilities, conformal yield intervals, source checksums, automated audits, and an
> interactive Streamlit evidence interface.

License: MIT.
