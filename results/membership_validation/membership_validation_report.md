# Fuzzy V1 membership validation

Frozen config SHA-256: `6cef0aee9d601ac60f07fd6ae0c813c9d7517024e8ea5607633f7668c4241e93`.

Frozen Numeric test pool: 6,307 requests, 64,685 eligible request–route rows; 64,685 supported M2b predictions.

Time is relative to the fastest eligible route per request, including routes without predictions. Unsupported risk is excluded from the risk distribution, not set to zero.

This is exploratory diagnosis of frozen V1, not tuning or an independent validation of new anchors.

## Additional travel time (minutes)

Anchors: 0.0, 5.0, 15.0. Boundedness, normalization, coverage, anchors, continuity near knots, and boundaries passed.

![Distribution](time_distribution.png)

Median: 50; P95: 85. Lower/upper saturation: 9.75% / 70.68%.
Band counts (low to high): 6307, 630, 12029, 45719.
Mean membership: Short 0.099, Moderate 0.135, Long 0.766.
Distinct values collapse at a shoulder in 6,307 of 6,307 requests with at least two distinct values (lower: 0; upper: 6,307).

## M2b predicted timing risk (%)

Anchors: 0.5, 2.0, 5.0. Boundedness, normalization, coverage, anchors, continuity near knots, and boundaries passed.

![Distribution](risk_distribution.png)

Median: 0.109; P95: 5.95. Lower/upper saturation: 69.24% / 9.75%.
Band counts (low to high): 44791, 7287, 6300, 6307.
Mean membership: Low 0.753, Medium 0.096, High 0.152.
Distinct values collapse at a shoulder in 6,307 of 6,307 requests with at least two distinct values (lower: 6,307; upper: 0).

## Interpretation

Time bands: 0, (0, 5), [5, 15), and ≥15 minutes. Risk bands: ≤0.5%, (0.5%, 2%], (2%, 5%), and ≥5% for the frozen V1 anchors.

Shoulder collisions diagnose loss of discrimination on one axis, not ties in the complete Fuzzy score. Retain V1 as the reference. Consider alternative anchors only if the observed collisions matter for route choices; validate any alternative on independent dates. These data do not establish what passengers subjectively consider short or high risk.
