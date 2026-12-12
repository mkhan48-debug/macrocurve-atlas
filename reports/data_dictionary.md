# Data dictionary

The machine-readable dictionary lives at `data/metadata/data_dictionary.csv`. Every model
feature records its source, series identifier, native frequency, units, seasonal adjustment,
information-timing rule, transformation, and missing-data policy.

## Timing rules

- Macroeconomic values enter a snapshot only when `release_timestamp <= information_cutoff`.
- The selected vintage must also satisfy `vintage_date <= information_cutoff`.
- Treasury predictors use the latest available market close strictly before a policy decision.
- Model outcomes never enter a training fold on or after the forecast date.
- Exact maturity fields remain missing when the source maturity did not exist. Nelson-Siegel
  factors may use the other observed maturities, with the maturity count and fit error retained.

## Provenance

Live source clients retain the original URL, retrieval timestamp, SHA-256 source version, and
Treasury methodology regime. The frozen run uses Philadelphia Fed RTDSM, Federal Reserve
Board materials, FRED policy-rate history, and the U.S. Treasury archive. Optional demo rows
use `synthetic_demo_generator` and carry a dataset-kind warning throughout the pipeline and
dashboard.

