# Experiment C questionnaire

[Open the participant questionnaire](questionnaire.html). It runs offline in a browser and downloads a CSV after all six cases. Share the HTML file itself with participants. The JSON stimulus file contains the answer key and is for the organizer.

## Administration

Recruit people with prior public transport experience. Aim for 9–12 participants and use six as the minimum for an exploratory report. Assign a study code such as P001 before the session, and collect the six-case CSV through the organizer's designated channel. Assign versions V1–V6 in rotation. For a second block of three participants, V1, V3 and V5 give all three condition rotations. A complete block of six balances all case positions and condition assignments. Allow about 8–12 minutes and ask participants to work independently in one sitting.

The objective screen presents one explanation per case, the same route data and definitions, and four questions. The decision screen retains the route display and collects a route choice, a short reason, and six ratings. There is no answer feedback during the session. The timer runs from first display of each case through submission of its four comprehension answers. It includes reading and answering time.

| Version | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| V1 | C01 / E0 | C02 / E1 | C06 / E2 | C03 / E2 | C05 / E1 | C04 / E0 |
| V2 | C02 / E2 | C03 / E0 | C01 / E1 | C04 / E1 | C06 / E0 | C05 / E2 |
| V3 | C03 / E1 | C04 / E2 | C02 / E0 | C05 / E0 | C01 / E2 | C06 / E1 |
| V4 | C04 / E0 | C05 / E1 | C03 / E2 | C06 / E2 | C02 / E1 | C01 / E0 |
| V5 | C05 / E2 | C06 / E0 | C04 / E1 | C01 / E1 | C03 / E0 | C02 / E2 |
| V6 | C06 / E1 | C01 / E2 | C05 / E0 | C02 / E0 | C04 / E2 | C03 / E1 |

## Response collection

Each download uses one row per case and includes the anonymous study code, assigned version, task order, explanation condition, four answers, reading and answer time, route choice, reason, and six ratings. Store the anonymous exports in the study's response location. The repository CSV is a header-only template. Avoid identifying details in reasons and review the free-text responses for them before sharing any extracts.

Analyze the exports from the repository root.

```sh
python -m src.explanation.run_experiment --responses /path/to/P001-experiment-c.csv /path/to/P002-experiment-c.csv --output /path/to/study-results
```

The analysis uses complete six-case blocks and reports incomplete blocks separately. The case JSON describes all questions and keyed codes. Inspect free-text reasons alongside choices. Code whether a reason identifies time, estimated risk, passenger need, a hard limit, or an uncertainty misconception. A reason can receive several codes. Summarize recurring reasons and preserve participants' ability to choose differently when they understand the trade-off.
