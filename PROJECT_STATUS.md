# Project status

## Verified on December 11, 2026

- `uv run macrocurve all --source live`: passed
- `uv run macrocurve audit --source live`: 9 of 9 checks passed
- `uv run pytest --cov=macrocurve --cov-report=term-missing`: 35 tests passed
- `uv run ruff check .`: passed
- Streamlit application test harness: zero exceptions
- Research memo: rendered and visually inspected
- Presentation: rendered and visually inspected

## Frozen real-data snapshot

- Snapshot ID: `macrocurve-live-a1f46557ad80ef42`
- Dataset kind: historical point-in-time
- Policy decisions: 256 (1994–2024)
- Macro revision rows: 21,268
- Treasury date/maturity rows: 104,078
- Meeting feature rows: 256
- Row-level audit records: 1,715,283
- Policy walk-forward predictions: 1,176
- Yield walk-forward predictions: 2,100
- Locked policy decisions: 24 (2022–2024)

Headline locked-test results: gradient boosting achieved 0.731 balanced accuracy, 0.731
macro F1, and 0.704 log loss. The previous-action baseline remained slightly stronger on
hard labels (0.762 balanced accuracy) but produced a much worse 7.196 log loss. Richer models
did not robustly beat zero-change persistence for 20-session Treasury yield responses.

The final December 2024 yield target is deliberately absent because its 20-session outcome
extends beyond the frozen Treasury archive.
