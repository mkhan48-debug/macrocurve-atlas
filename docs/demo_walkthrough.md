# Two-minute product walkthrough

This is a recording script, not evidence of live-data performance. Keep the synthetic-demo
banner visible throughout any recording made from the included artifacts.

## 0:00-0:20 - Research question

Open the Overview tab. Explain that the project reconstructs the information available before
a policy decision and tests whether macro features add value beyond persistence and yield-only
baselines. Point to the explicit information contract.

## 0:20-0:50 - Historical meeting

Open Meeting explorer and select a date. Read the information cutoff, then show inflation,
unemployment, the 2-year yield, the 2s10s spread, and policy probabilities. Open the exact
vintage records to show that every release predates the cutoff.

## 0:50-1:15 - Curve and vintage views

Open Yield curve and compare two dates. Explain level, slope, and curvature. Then open Vintage
comparison and show the first release beside the later revision. State why a final revised value
would create hindsight in a historical backtest.

## 1:15-1:45 - Evaluation

Open Evaluation. Show the policy probability timeline and reliability diagram. Switch to the
yield experiment and compare rolling error with the persistence baseline. Explain that all
preprocessing, calibration, and fitting happen inside chronological folds.

## 1:45-2:10 - Audit and conclusion

Open Audit and provenance. Show the release-alignment, probability, manifest, and cutoff checks.
Download one audit table. Conclude that the project's contribution is a trustworthy experiment:
a richer model may win, or a simple baseline may remain stronger.

## Recording checklist

- Run `uv run macrocurve all` immediately before recording.
- Keep the synthetic-data warning visible unless using a verified live snapshot.
- Do not read the slides verbatim.
- Do not claim causality, profitability, or guaranteed policy accuracy.
- Keep the final recording between two and three minutes.

