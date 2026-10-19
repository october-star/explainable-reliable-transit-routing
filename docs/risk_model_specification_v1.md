# Risk Model Specification v1

**Status:** Proposed specification; no model has been fitted.  
**Scope:** Bern → Zürich HB, direct or one transfer at Olten; explicit applicable GTFS `transfer_type=2` rules.  
**Evidence baseline:** GTFS `20260916`, operating date 17 September 2026, documented in [Data Validation Report v1](data_validation_report_v1.md).

## 1. Objective and available data

Estimate the probability that a planned connection fails its transfer requirements because of insufficient transfer time, cancellation, or a non-stopping event. This is a **modelled connection-failure probability**, not an observed passenger missed-connection probability or an estimate of whole-journey punctuality.

The baseline provides 99.50% strict planned-time agreement at Bern and Zürich HB, 271 planned journeys, and seven threshold-based transfer-time shortfalls. These are feasibility evidence from one day and a restricted corridor, not training or out-of-sample performance evidence. Additional historical operating days are required for probability estimation.

Inputs are scheduled GTFS events and transfer rules, together with exactly linked historical IST records. Preserve operating dates, journey/station identifiers, source references, observation statuses, cancellations, and conflicts. One historical sample is a unique `(operating date, incoming journey and visit, outgoing journey and visit, transfer station)` pair. Deduplicate connections reused by multiple origin–destination candidates.

## 2. Task 2.1 — Risk definition and labels

For incoming train A and outgoing train B at transfer station S, define:

- \(a_A^s\), \(d_B^s\): scheduled arrival and departure.
- \(a_A^r\), \(d_B^r\): usable historical `REAL` arrival and departure.
- \(m\): applicable minimum transfer time, in seconds.
- \(b=d_B^s-a_A^s-m\): scheduled transfer slack.
- \(\delta_A=a_A^r-a_A^s\), \(\delta_B=d_B^r-d_B^s\): arrival and departure delays.

Historical slack and the timing-failure event are:

\[
b^r=b+\delta_B-\delta_A,\qquad
Y_{\mathrm{time}}=\mathbf{1}[b^r<0].
\]

Let \(C=1\) when an exactly linked required transfer event is cancelled or marked as non-stopping. The target is:

\[
Y=C\;\lor\;((1-C)\land Y_{\mathrm{time}}),\qquad
p(t_0)=P(Y=1\mid\mathcal{I}_{t_0}),
\]

where \(\mathcal{I}_{t_0}\) contains only information available at prediction time. Negative scheduled slack makes a candidate infeasible before modelling and is rejected by routing.

Apply labels in this order:

| Evidence | Label and reason |
| --- | --- |
| Confirmed cancellation or non-stop at either exactly linked required event | `1`; `cancelled` or `not_stopping`. This known failure is sufficient even if the other event lacks timing data. |
| No confirmed disruption; both events uniquely matched, planned times consistent, timestamps nonempty and status `REAL` | `1` if historical slack < 0; otherwise `0`. Reasons: `insufficient_time` or `timing_feasible`. Equality at zero is feasible under this threshold. |
| Otherwise | `null`; retain the reason, such as `missing_REAL`, `schedule_conflict`, `ambiguous_match`, or `unknown_status`. Exclude from numeric label estimation and report separately. |

Never replace missing observations with zero delay. `PROGNOSE`, `GESCHAETZT`, `UNBEKANNT`, blank, and unrecognized statuses are not actual-time labels. Preserve cancellations instead of dropping failed candidates. A cancellation on an ambiguously linked or conflicting record is not confirmed evidence for that event. Do not shift dates or wrap GTFS times ≥24 hours to force agreement.

**Manual verification against the two validated Olten cases:** both use planned platforms 10 → 2 and \(m=300\) seconds.

| Quantity | IR17 2811 → IR55 1761 | IR17 2813 → IR55 1763 |
| --- | --- | --- |
| Scheduled arrival / departure | 07:54:00 / 07:59:00 | 08:54:00 / 08:59:00 |
| `REAL` arrival / departure | 07:55:32 / 07:59:37 | 08:54:22 / 08:59:57 |
| Arrival / departure delay | 92 s / 37 s | 22 s / 57 s |
| Scheduled slack | 300 − 300 = 0 s | 300 − 300 = 0 s |
| Historical slack | 0 + 37 − 92 = **−55 s** | 0 + 57 − 22 = **+35 s** |
| Label | **1: insufficient_time** | **0: timing_feasible** |

Neither case is cancelled. Their available historical windows are 245 and 335 seconds. The second case shows why arrival delay alone is inadequate: the outgoing train's departure delay preserves the connection. These labels describe time requirements on planned platforms, not verified passenger outcomes.

## 3. Task 2.2 — Prediction time and features

The v1 experiment uses one fixed decision time: **10 minutes before the candidate journey's scheduled origin departure**, in `Europe/Zurich`. All connection scores on that journey share this \(t_0\). This is a pre-trip model, with no subsequent updates.

Use only schedule features and historical summaries available before \(t_0\):

| Feature group | v1 fields |
| --- | --- |
| Connection geometry | Transfer station, incoming/outgoing routes, planned platform pair, minimum transfer time, scheduled transfer window and slack |
| Calendar and timing | Operating-day type: weekday/weekend; two-hour bucket of scheduled outgoing departure |
| Historical paired outcomes | Prior-day paired arrival/departure delays, their difference, disruption flags, valid sample count, distinct-day count, unknown-label count |

Keep both delays from the **same historical operating day and connection**. Their difference determines transfer slack; independent resampling would discard their dependence. Scheduled features define comparable groups; paired delay observations determine the empirical distribution.

**Leakage controls:**

1. For a prediction on day D, use only completed historical operating days strictly before D, with data available by \(t_0\). Recompute all aggregates within each training window.
2. Never use the queried day's final IST times, final statuses, cancellations discovered later, or downstream actual arrivals as features. They are labels only. The daily IST extract does not provide a reconstructable sequence of pre-trip forecasts, so v1 has no real-time delay features.
3. Generate candidates from the frozen schedule before attaching outcomes. Keep cancelled candidates in evaluation.
4. Split by operating day, never by randomly selected rows or connections that can share train events. Fit pooling choices, thresholds, and scoring parameters without the test days.
5. Record the schedule version. The frozen local feed supports retrospective experiments; its operational publication timestamp has not been independently established, so exact reconstruction of the historical information set is not claimed.

## 4. Initial estimation and insufficient-history policy

Use a transparent empirical estimator over paired histories, with Laplace smoothing. Select the first eligible comparison group:

1. Same transfer station, incoming/outgoing route pair, two-hour departure bucket, and weekday/weekend type.
2. If insufficient, pool the time buckets and day types within the same station and route pair; expose this fallback in the output.

Do not pool across stations or construct synthetic pairs by independently drawing the two trains' delays. Cross-feed route identifiers require an explicit mapping before histories can be combined.

For usable history i, retain disruption indicator \(C_i\), or, for a non-disrupted history with both `REAL` events, \(Z_i=\delta_{A,i}-\delta_{B,i}\). For the queried scheduled slack b, estimate:

\[
k(b)=\sum_{i=1}^{n}\left(C_i+(1-C_i)\mathbf{1}[Z_i>b]\right),\qquad
\widehat p(b)=\frac{k(b)+1}{n+2}.
\]

For disrupted histories, count one failure without requiring \(Z_i\). For other histories, compare the **query's slack** with the paired delay difference; do not reuse labels calculated at a different scheduled slack. The assumption that these prior pairs are comparable to the query must be checked on later dates.

Provisional v1 availability requirements are **at least 30 usable unique historical pairs, at least 10 distinct prior operating days, and at least 80% usable-label coverage** in the selected group. These are pilot safeguards, not statistically established sufficiency guarantees; freeze them before evaluation. Report raw unique-pair counts, not a claimed number of independent observations.

If neither group qualifies, return `risk_probability=null` with `insufficient_history` or `low_label_coverage`. Do not return zero, a smoothing-prior-only value, or a fabricated confidence score. Unknown records do not contribute to n but do contribute to the coverage denominator. Even high coverage does not remove possible bias from non-random missingness.

For available estimates, obtain a descriptive 95% interval by resampling whole operating days, retaining within-day pairs, with 1,000 bootstrap draws and a fixed recorded seed of 42. This reflects sampling variability, not guaranteed calibration. Do not use intervals based on treating shared train events as independent.

**Current baseline:** only 17 September 2026 is available. It supplies no eligible prior-day history for predictions on that day and only one historical day for a later query. Under v1, probability estimates are therefore unavailable; the two examples above validate labels only.

## 5. Task 2.3 — Model and routing interface

**Input:** `as_of_time`, `operating_date`, `feed_version`, incoming/outgoing `trip_id` and stop-visit identifiers, normalized transfer station, scheduled arrival/departure, applicable transfer-rule reference and minimum time, planned platform pair, route identifiers, and access to a history store with availability timestamps. Historical final outcomes are not request-time features.

**Output:**

| Field | Meaning |
| --- | --- |
| `risk_probability` | Estimated composite connection-failure probability in [0,1], or `null` |
| `risk_interval_95` | Day-bootstrap interval, or `null` |
| `n_valid_history` | Unique usable pairs contributing to estimation, including confirmed disruptions |
| `n_history_days` | Distinct operating days contributing usable history |
| `n_unknown_history`, `label_coverage` | Missing-label diagnostics; coverage is `null` if there are no eligible records |
| `availability` | `available`, `insufficient_history`, `low_label_coverage`, `invalid_input`, or `unsupported_transfer_rule` |
| `cohort_level` | Selected exact or pooled group; `null` when no group qualifies |
| `as_of_time`, `history_cutoff_exclusive` | Prediction timestamp and exclusion boundary for historical operating days |
| `model_version`, `feed_version` | Reproducibility identifiers |

Example for the first Olten case using only the currently available dataset:

```json
{
  "model_version": "risk-v1",
  "feed_version": "20260916",
  "as_of_time": "2026-09-17T06:57:00+02:00",
  "history_cutoff_exclusive": "2026-09-17",
  "risk_probability": null,
  "risk_interval_95": null,
  "n_valid_history": 0,
  "n_history_days": 0,
  "n_unknown_history": 0,
  "label_coverage": null,
  "availability": "insufficient_history",
  "cohort_level": null
}
```

For candidates with all required connection probabilities available, the initial ranking interface is:

\[
\operatorname{score}_{minutes}(r)=T^s_{minutes}(r)
+\lambda\sum_{j\in\operatorname{transfers}(r)}\widehat p_j,
\]

where lower scores rank first and \(\lambda\) is a penalty in minutes per unit of risk, chosen on validation days and recorded in the routing configuration. The sum is a ranking penalty, not a calibrated whole-route failure probability; no independence assumption or product of connection-success probabilities is made. V1 contains at most one transfer.

If any required probability is unavailable, return a schedule-only fallback with an explicit unscored-risk flag; do not silently substitute zero or compare it as a fully risk-scored route. Direct journeys have no transfer penalty, which does **not** mean they are free from cancellation or arrival-delay risk. Whole-journey reliability is outside this model's target.

## 6. Evaluation and acceptance criteria

Once multiple days are available, use forward-in-time training/validation/test splits. Evaluate available probabilities against known composite labels using Brier score, log loss, and calibration, with uncertainty grouped by operating day. Report prediction availability, unknown-label coverage, failure causes, and sample/day counts alongside every metric. Use clipping only for numerical log-loss calculation and record its value.

For routing, keep the candidate set and time constraints fixed, compare against shortest scheduled duration, and report modelled failure frequency, planned duration, observed outcomes where available, and fallback frequency. Retain cancellations as failures; exclude unknown labels from numeric outcome metrics while reporting their count. Do not infer passenger behaviour from threshold labels.

V1 is ready for implementation when the two manual labels reproduce exactly, cancellation and unknown-status rules remain distinct, future-day information cannot enter features, and insufficient history yields explicit unavailability. **No predictive accuracy or routing improvement is claimed from the present single-day evidence.**
