# MacroCurve Atlas

## Research question

MacroCurve Atlas asks whether information genuinely available in real time about inflation,
labor markets, growth, and short-term policy conditions improves out-of-sample forecasts of
policy direction and selected Treasury-curve changes relative to transparent baselines.

## Why point-in-time data matter

Macroeconomic observations are revised. A backtest that joins a historical meeting to today's
database can give the model facts that were published months or years later. MacroCurve Atlas
therefore treats release timing as part of the model specification. Each meeting row carries an
explicit information cutoff, and each source observation retains its reference period, release
timestamp, vintage date, retrieval time, and source version.

## Data design

The raw layer uses long-form macro revisions, long-form Treasury yields by maturity, and a
canonical policy-event table. The model-ready table is generated rather than maintained by
hand. Exact maturity fields remain missing when no instrument was available; the system never
silently invents a historical maturity.

The frozen historical run combines Philadelphia Fed RTDSM vintages, official Federal Reserve
meeting and statement archives, FRED federal-funds target/range series, and the Treasury's
consolidated 1990–2024 daily par-yield archive. It contains 256 policy decisions, 21,268 compact
macro revision rows, and 104,078 observed Treasury date/maturity rows.

## Yield-curve representation

The term structure is summarized with Nelson-Siegel level, slope, and curvature factors. The
implementation profiles ordinary least squares over a deterministic decay grid and records the
fit error and number of observed maturities. Direct 2-year, 10-year, 2s10s, and 3m10y features
remain available alongside the factors.

## Experiments

The policy experiment predicts cut, hold, or hike probabilities. Regularized multinomial
logistic regression is the primary model because the meeting sample is small and coefficients
remain inspectable. Majority, previous-action, and yield-only models provide named baselines.
A small gradient-boosting model tests whether nonlinear interactions add out-of-sample value.

The yield experiment forecasts 20-business-day changes in the 2-year yield, 10-year yield, and
2s10s spread. Ridge regression is the primary model. Persistence, elastic net, and gradient
boosting provide comparisons. Split-conformal intervals use only an earlier calibration window.

## Evaluation design

The evaluator advances chronologically. For each forecast date, it fits on earlier outcomes,
fits preprocessing inside that training fold, and saves one immutable prediction. The default
experiment trains through 2015, validates through 2021, and reserves 2022 onward for the locked
test. Probability metrics emphasize balanced accuracy, macro F1, log loss, Brier score, and
calibration. Yield metrics use basis-point errors, directional accuracy, and interval coverage.

## Historical results

The locked 2022–2024 policy test contains 24 decisions. Gradient boosting achieved 0.731
balanced accuracy, 0.731 macro F1, 0.704 log loss, and a 0.385 multiclass Brier score. The
previous-action baseline was slightly stronger on hard labels (0.762 balanced accuracy and
0.793 macro F1) but was severely overconfident at turning points (7.196 log loss). The result
supports a careful interpretation: policy regimes are persistent, while nonlinear macro and
curve interactions add value mainly to probability quality.

For 20-session yield changes, the richer models did not establish a robust advantage over
zero-change persistence. Ridge improved 2-year MAE only marginally, from 30.91 bp to 30.67 bp;
persistence remained best for the 10-year yield (30.78 bp MAE) and 2s10s spread (13.70 bp MAE).
The negative result is retained rather than optimized away after inspecting the locked test.

## Limitations

Meeting samples are small, policy classes are imbalanced, and economic relationships change
across regimes. Release timestamps can require source-specific judgment. Calibration estimates
can be noisy. A predictive model does not capture the full deliberative policy process, and
feature importance does not establish causality. No output is an investment recommendation.

## Conclusion

The contribution is methodological discipline backed by a real run: a research system that
makes hindsight visible, keeps simple baselines in view, quantifies uncertainty, and preserves
1.7 million source-to-meeting audit records. It found useful policy probability structure and
also documented that richer yield models failed to earn their complexity. Both findings remain
scientifically useful because the test boundary and missing outcomes were respected.

