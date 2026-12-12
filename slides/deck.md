# MacroCurve Atlas

Vintage-aware monetary-policy and Treasury yield-curve research

---

# Research question

Does real-time macro information improve policy and yield forecasts beyond simple baselines?

---

# Why vintages matter

A reference period describes the economy. A release timestamp describes when an analyst could
know it. Later revisions belong to different information sets.

---

# System architecture

Public sources -> immutable raw tables -> point-in-time snapshots -> curve factors ->
walk-forward models -> evaluation and dashboard

---

# Yield-curve representation

Nelson-Siegel level, slope, and curvature compress the term structure without hiding the
published maturities or their availability.

---

# Policy experiment

Majority and previous-action baselines compete with yield-only, macro-only, combined logistic,
and gradient-boosting models.

---

# Yield experiment

Persistence competes with ridge, elastic net, and gradient boosting for 20-business-day changes.

---

# Locked evaluation

Every forecast trains only on earlier outcomes. Calibration and preprocessing remain inside the
chronological fold. The locked test begins in 2022.

---

# Research interface

Historical meeting snapshot, yield curve, vintage comparison, model evaluation, and row-level
provenance remain connected in one dashboard.

---

# Conclusion

The project tests a claim under real information constraints. A baseline win remains an honest,
useful result.

