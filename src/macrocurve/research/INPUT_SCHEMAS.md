# Real-data assembly contract

`macrocurve.research` accepts three already-frozen canonical tables. Retrieval is
kept outside the assembler so raw snapshots can be checksummed and reviewed before
modeling.

## `macro_observation`

One row represents one released revision of one reference period. The primary key
is `series_id + reference_period + release_timestamp + vintage_date`. Required
columns are defined by `macrocurve.data.schemas.MACRO_COLUMNS`. The operative
availability field is `release_timestamp`; `observation_date` is never treated as
a release date.

## `treasury_curve`

One row represents one exact maturity on one published curve date. The primary
key is `date + maturity_months`. Yields are stored in percentage points. A
historically unavailable maturity must have `availability_flag = false` and a
missing `yield_percent`. The assembler does not interpolate exact-maturity
features or targets.

## `policy_event`

One row represents one policy decision. The primary key is `decision_date`.
Before/after range bounds are in percentage points, while `action_bps` is in basis
points. `source_document_id` should identify the official statement or decision
document from which the event was constructed.

## Timing contract

- Predictors are frozen at 23:59:59 America/New_York on the previous business day.
- Macro features use only revisions released by that cutoff.
- Treasury predictors use the latest available close no later than that cutoff.
- Yield targets use exact maturities from the prior close to the configured
  post-decision trading-session horizon.
- `yield_target_available_date` and `policy_target_available_date` remain in the
  output so walk-forward training can exclude outcomes that were not yet known.
