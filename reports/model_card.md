# Model card: MacroCurve Atlas

## Intended use

MacroCurve Atlas supports research, teaching, and the preparation of monetary-policy memos.
It reconstructs historical information sets, estimates policy-action probabilities, forecasts
selected near-term Treasury-curve changes, and exposes the evidence behind every feature.

## Prohibited use

- Automated policy or investment decisions
- Unsupported buy or sell recommendations
- Causal claims based on coefficients, SHAP values, or predictive relationships
- Claims beyond the frozen 1994–2024 historical sample or 2022–2024 locked test
- Retrospective forecasts that use later macro revisions or same-day post-decision yields

## Data

The frozen run uses Philadelphia Fed RTDSM macro vintages, U.S. Treasury daily par yields,
FRED federal-funds rate and target/range histories, and primary Federal Reserve meeting and
statement materials. It covers 256 decisions from 1994–2024. A deterministic synthetic mode
remains available for offline software testing and is clearly labeled.

## Targets

- Policy direction: cut, hold, or hike, based on the change in the target-range midpoint.
- Yield changes: 2-year, 10-year, and 2s10s changes over 20 business days, in basis points.

## Model families

The policy experiment compares a majority baseline, previous-action persistence, yield-only
logistic regression, macro-only logistic regression, combined regularized logistic regression,
and a conservative gradient-boosting challenger. The yield experiment compares zero-change
persistence with ridge, elastic net, and gradient boosting.

## Evaluation

All predictions use expanding windows. Preprocessing fits inside each training fold. The default
design trains through 2015, validates through 2021, and locks the 2022 onward test period.
Classification reports balanced accuracy, macro F1, log loss, multiclass Brier score, per-class
recall, confusion matrices, reliability, and expected calibration error. Regression reports MAE,
RMSE, direction, conformal interval coverage, and interval width.

The locked test contains 24 policy decisions. Gradient boosting recorded 0.731 balanced
accuracy and 0.704 log loss. The previous-action baseline had higher hard-label balanced
accuracy (0.762) but much worse log loss (7.196). Yield challengers did not robustly outperform
zero-change persistence at the 20-session horizon.

## Calibration and uncertainty

Probability calibration uses the chronological tail of the training history and never the test
row. Yield intervals use split-conformal residual quantiles from a held-out calibration window.
The dashboard presents probabilities and intervals as estimates, not certainties.

## Known failure modes

- Small meeting-level samples and class imbalance
- Regime change across inflation and interest-rate environments
- Incomplete or disputed historical release timestamps
- Missing maturities and changes in Treasury curve methodology
- Sensitivity of calibration estimates to small validation windows
- Predictive associations mistaken for causal explanations

## Monitoring and update policy

Each refresh creates a new immutable source manifest and model-run record. A refresh must pass
the release-alignment, prior-close, training-boundary, probability, and missing-maturity tests
before any result is published. Performance should be reviewed by regime and against the named
baselines rather than by aggregate accuracy alone.

