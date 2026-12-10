# Passenger meanings and route-ranking sensitivity

**Member B · Biel/Bienne → Luzern via Bern or Olten · 4 December 2026**

Across 6,307 requests, tightening the risk anchors changed the first-choice route for 4,330 requests under the Balanced preference. Across all requests, the recommended routes added an average of 10.76 scheduled minutes relative to V1, while their mean predicted risk of insufficient transfer time fell from 1.963% to 0.255%. The experiment establishes sensitivity of the ranking. Passenger judgements are still being collected.

## Anchor sensitivity

The frozen test week covers 16–22 November 2026 and contains 64,685 request–candidate rows. All 6,307 requests have full risk coverage. We retained the project’s M2b probabilities, candidate eligibility, 27 rule consequents, Sugeno scoring, preference presets and original tie-breaking. The V1 replay reproduced all 194,055 stored candidate–profile scores within the configured tolerance and all 18,921 first choices exactly. Only the specified anchor triples changed. Each entry below gives the percentage of requests retaining the V1 first choice for the same preference.

| Configuration | Extra time (min) | Risk (%) | Time-first | Balanced | Reliability-first |
|---|---|---|---:|---:|---:|
| V1 · Original | 0 / 5 / 15 | 0.5 / 2 / 5 | 100.00 | 100.00 | 100.00 |
| V2 · Stricter time | 0 / 3 / 10 | 0.5 / 2 / 5 | 100.00 | 100.00 | 100.00 |
| V3 · Tolerant time | 0 / 8 / 20 | 0.5 / 2 / 5 | 48.17 | 69.53 | 100.00 |
| V4 · Stricter risk | 0 / 5 / 15 | 0.25 / 1 / 3 | 100.00 | 31.35 | 83.75 |
| V5 · Tolerant risk | 0 / 5 / 15 | 1 / 3 / 8 | 100.00 | 100.00 | 69.53 |

**Which input matters most?** Averaging the first-choice change rate equally across each factor’s two alternatives and three preferences gives 19.23% for risk and 13.72% for time. The answer depends on the preference. Under Time-first, only more tolerant time anchors changed the winner (3,269 requests). Under Reliability-first, only risk anchors changed it. The two factors were perturbed by different amounts, so this comparison applies to these four alternatives and this corridor.

**First choice and full ranking measure different effects.** Each run contained 301,498 within-request candidate pairs. We count strict reversals among pairs strictly ordered under both settings. A score difference of at most 1e-9 is a tie. The CSV gives the numerator, denominator and all tie transitions. V2 preserved every Time-first winner while reversing 10.65% of comparable pairs. Across all 15 runs, zero selected routes were Pareto-dominated on scheduled travel time and predicted risk. The risk column measures predicted insufficiency of transfer time. The test does not measure actual missed connections or passenger satisfaction.

## Passenger meanings and evidence

Zadeh represents a word such as “short” by a fuzzy set, allowing one numerical value to belong partly to adjacent terms. This makes graded transitions a defensible modeling choice. [Zadeh (1975)](https://doi.org/10.1016/0020-0255(75)90036-5)

Wang and colleagues use fuzzy logic to rank itineraries by route attributes and traveler preferences. Chowdhury and O’Sullivan fit a fuzzy model of public-transport risk taking to survey responses and tune its membership functions. These studies motivate comparison with passenger judgements. Our numerical anchors, rule scores and the survey’s 30-minute missed-connection cost are project assumptions. [Wang et al. (2022)](https://doi.org/10.1080/15472450.2021.1890071) · [Chowdhury & O’Sullivan (2018)](https://doi.org/10.1080/03081060.2018.1407520)

**Survey status.** Two separate anonymous forms (Chinese and English) each contain the same ten required single-choice questions for 5–10 public-transport users. No participant responses are included in this release. Q1–Q4 ask about 2, 5, 10 and 15 extra minutes. V1 predicts Short, Moderate, Moderate/Long (tie), and Long. Q5–Q8 ask about risks of 0.5%, 2%, 5% and 10%. V1 predicts Low, Medium, High and High. Q9 records stated preference. Q10 asks participants to choose between two actual project routes or accept both. Both forms withhold the V1 answers. On receipt, report option counts, proportions, all modal human labels, and agreement with any tied V1 label. Cross-tabulate Q9 by Q10 and keep “both acceptable” separate. A convenience sample can identify disagreements worth investigating, but cannot establish population thresholds.

**Decision.** Keep V1 as the reference configuration for comparative experiments. The Balanced profile is particularly sensitive to stricter risk anchors. A decision to recalibrate should use the actual survey responses and Member A’s evidence on the distribution and saturation of inputs.

## Reproduction

Source revision `7c4467172da3c5cfd9af47c3a22aae74304c45a7`. From the project root, run `python validation/semantic_sensitivity/run_sensitivity.py`. The script loads the original scoring classes, verifies the frozen request and candidate file hashes and checks V1 against saved results before exporting the table and heatmap. If the handoff is unpacked elsewhere, add `--repo /path/to/explainable-reliable-transit-routing`. [Project source](https://github.com/october-star/explainable-reliable-transit-routing/tree/7c4467172da3c5cfd9af47c3a22aae74304c45a7)

Export one CSV per language, then run `python validation/semantic_sensitivity/analyze_survey.py chinese.csv english.csv --out private_results`. The script strips timestamps and unrelated columns, preserves identical submissions as separate respondents, and exports the anonymized rows, item summaries and preference-by-route counts. Share aggregate results with the team.
