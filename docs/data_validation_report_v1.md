# Data Validation Report v1

**Project:** Explainable and Reliable Transit Routing  
**Report version:** 1.0  
**Report date:** 18 October 2026  
**Experiment ID:** `data_validation_v1_20260917`  
**GTFS feed version:** `20260916`  
**Operating date:** 17 September 2026 (`20260917`)

## 1. Purpose and overall finding

This validation establishes the technical feasibility of linking historical delay records to scheduled train services and stations, constructing candidate journeys, and evaluating their transfer timing using historical observations.

The principal evidence is a **99.50% strict planned-time match rate**, **271 scheduled candidate journeys**, and **7 candidate journeys with insufficient historical transfer time** under the applicable minimum-transfer-time rules.

These results come from **one operating day and a restricted rail corridor**. They demonstrate that the data-processing approach is workable within this scope. They do not establish network-wide coverage, general predictive reliability, or observed passenger missed-connection rates.

## 2. Data and experimental scope

| Item | Baseline configuration |
| --- | --- |
| Static timetable | Swiss GTFS feed `20260916` |
| GTFS coverage | 14 December 2025–12 December 2026 |
| Historical observations | `2026-09-17_istdaten.csv` |
| Operating date | 17 September 2026 |
| Initial station validation | Bern and Zürich HB |
| Additional transfer station | Olten |
| Journey direction | Bern → Zürich HB |
| Candidate structures | Direct, or one transfer at Olten |
| Scheduled departure window | 06:00 inclusive to 22:00 exclusive |
| Maximum scheduled journey duration | 180 minutes |
| Maximum scheduled transfer window | 60 minutes |
| Transfer policy | Explicit, applicable `transfer_type=2` rules with `min_transfer_time` |
| Historical timing policy | Usable `REAL` observations only |
| Platform assumption | Scheduled GTFS platforms; actual platforms are not established |

The audit scanned 36,233,985 GTFS stop-time records and 2,602,166 historical records. Service-calendar evaluation identified 9,463 active service IDs for the operating date. Re-extracted Bern and Zürich HB visits agreed with the existing timetable in trip ID, stop ID, stop sequence, and scheduled arrival and departure times.

GTFS supplies the necessary schedule structure: `stop_times.txt` contains arrival times, departure times, stop sequences, and boarding/alighting restrictions; `stops.txt` identifies stops and parent stations; and `transfers.txt` supplies transfer restrictions and minimum transfer times. Service calendars determine whether the referenced services operate on the selected date.

## 3. Record linkage and validation evidence

Records are linked using the operating date, exact journey identifier, and normalized station identifier. GTFS `original_trip_id` is matched to IST `FAHRT_BEZEICHNER`; the original GTFS `trip_id` remains the internal timetable key. Station identifiers are resolved through GTFS parent-station and identifier metadata using historical `SLOID` and `BPUIC` values. Station names and displayed line names are not used as unique linkage keys.

A strict match requires an unambiguous event assignment and agreement with every available historical planned arrival/departure timestamp. At least one historical planned timestamp must be present. This definition allows a legitimately absent arrival at an origin or departure at a terminus; it does not imply that both timestamps or both actual observations are available.

| Measure | Bern | Zürich HB | Combined |
| --- | ---: | ---: | ---: |
| Scheduled station visits | 1,643 | 1,926 | 3,569 |
| Unique journey-and-station matches | 1,643 | 1,926 | 3,569 |
| Strict planned-time matches | 1,636 | 1,915 | 3,551 |
| Planned-time conflicts | 7 | 11 | 18 |
| Matched records flagged as cancelled | 10 | 31 | 41 |
| Usable `REAL` arrival observations | 1,057 | 1,562 | 2,619 |
| Usable `REAL` departure observations | 1,049 | 1,551 | 2,600 |

The strict planned-time match rate is **3,551 / 3,569 × 100 = 99.50%**, rounded to two decimal places. Its denominator is scheduled station visits at Bern and Zürich HB, not all historical records or all Swiss train services. These visits cover 3,425 distinct GTFS trips. Cancellation flags and observation availability are separate dimensions and must not be added to the matching categories.

Of the 18 conflicting visits, 12 have planned-time differences of one to three minutes; six have arrival-date differences of −86,400 seconds. These records are retained for inspection and excluded from strict timing replay. Their causes have not been established, and no automatic date correction is applied.

Reverse coverage is lower than the journey-and-station match rate: 3,569 of 3,636 historical records at the two stations can be assigned to the extracted timetable, or **98.16%**. The remaining 67 include 50 records marked as additional services and 17 without that flag. They are not forced onto similar scheduled train numbers.

Adding Olten yields 4,381 scheduled visits across the three stations. All 812 Olten visits have unique journey-and-station matches and consistent available planned times. Across all three stations, 74 historical records remain unassigned, including seven at Olten.

## 4. Candidate journeys and historical transfer replay

Candidates are generated from the schedule before historical outcomes are attached. Generation checks service validity, stop order, scheduled chronology, boarding/alighting permission, and the stated search limits. Frequency-based templates are excluded. This ordering prevents retrospectively removing unsuccessful journeys from the planned candidate set.

| Candidate structure | Scheduled candidates | Required observed timings satisfy the model | Insufficient transfer time | Cancellation-related disruption |
| --- | ---: | ---: | ---: | ---: |
| Direct Bern → Zürich HB | 64 | 61 | Not applicable | 3 |
| Bern → Olten → Zürich HB | 207 | 195 | 7 | 5 |
| **Total** | **271** | **256** | **7** | **8** |

An additional 66 potential transfer combinations were excluded because no explicit applicable transfer rule was found, and 32 because the scheduled transfer window was below the minimum. The 271 retained candidates are not an exhaustive set of all possible corridor journeys. Candidates may share trains and observations, so they are not independent statistical samples.

For an incoming train A, an outgoing train B, and the applicable minimum transfer time m:

```text
Scheduled transfer window = scheduled departure(B) − scheduled arrival(A)
Scheduled transfer slack  = scheduled transfer window − m
Historical transfer window = observed departure(B) − observed arrival(A)
Historical transfer slack  = historical transfer window − m
                          = scheduled transfer slack
                            + departure delay(B) − arrival delay(A)
```

The final equality applies to records whose planned timestamps agree between the two sources. A negative historical slack is labelled `insufficient_time`; a nonnegative slack satisfies the model's timing requirement. Both trains' delays matter.

### The seven insufficient-transfer-time cases

All seven cases transfer from IR17 to IR55 at Olten, using scheduled platform 10 → platform 2. Each has a scheduled five-minute transfer window and an explicit five-minute minimum, giving zero scheduled slack.

| Bern departure | Incoming train | Outgoing train | Olten scheduled arrival / departure | Arrival delay (s) | Departure delay (s) | Historical slack (s) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 06:07 | 2809 | 1759 | 06:54 / 06:59 | 73 | 66 | −7 |
| 07:07 | 2811 | 1761 | 07:54 / 07:59 | 92 | 37 | −55 |
| 09:07 | 2815 | 1765 | 09:54 / 09:59 | 21 | 20 | −1 |
| 12:07 | 2821 | 1771 | 12:54 / 12:59 | 53 | 36 | −17 |
| 17:07 | 2831 | 1781 | 17:54 / 17:59 | 73 | 15 | −58 |
| 18:07 | 2833 | 1783 | 18:54 / 18:59 | 77 | 51 | −26 |
| 20:07 | 2837 | 1787 | 20:54 / 20:59 | 51 | 42 | −9 |

For example, train 2811 arrived at Olten at 07:55:32 and train 1761 departed at 07:59:37, both with `REAL` status. The available window was 245 seconds against a 300-second minimum, leaving −55 seconds of slack. The original IST records are at lines 341,481 and 16,491, and the applicable transfer rule is at line 67,752 of `transfers.txt`, counting the header as line 1.

Conversely, the 08:07 Bern departure connecting trains 2813 and 1763 had arrival and departure delays of 22 and 57 seconds. Its historical window was 335 seconds, leaving +35 seconds of slack. The outgoing train's delay preserved the modelled connection.

**The seven cases are threshold-based timing shortfalls, not confirmed passenger missed connections.** Their deficits range from only one to 58 seconds. Their interpretation is sensitive to timestamp precision, minimum-transfer-time assumptions, actual platform changes, and passenger movement. They should not be reported as a measured missed-connection probability.

## 5. Fixed processing rules for v1

The following rules define the baseline and should remain unchanged in like-for-like comparisons. A change to these rules requires a separately labelled experiment.

| Condition | Retention and processing rule |
| --- | --- |
| Valid ordinary observation | Use a nonempty observed timestamp only when its status is `REAL`, linkage is unambiguous, available planned times agree, and the stop event is neither cancelled nor a pass-through. |
| Cancellation | Preserve the planned candidate and original cancellation flag. With an exact match, label affected replay as cancelled/disrupted; do not treat cancellation as a numeric delay or silently remove the candidate. |
| Pass-through / non-stopping event | Preserve `DURCHFAHRT_TF`; do not use the event for boarding or alighting. An exactly linked event can make the corresponding connection non-stopping/disrupted. |
| Missing timestamp or missing `REAL` observation | Preserve the missing value. If a required timing event is unavailable and no known disruption determines the result, classify the replay outcome as unknown. Never impute zero delay. |
| `PROGNOSE`, `GESCHAETZT`, `UNBEKANNT`, blank or unrecognized status | Preserve the original status and timestamp, if present. Exclude it from strict actual-time replay. A supplied forecast or estimate is not promoted to `REAL`. |
| Planned-time conflict | Keep the raw record, time differences, and conflict label. Exclude the entire conflicting visit from strict `REAL` timing replay; do not repair it using a tolerance or date shift. |
| Duplicate or ambiguous match | Use available planned timestamps to resolve repeated station visits only when the result is unique. Otherwise retain the ambiguity and exclude it from strict replay. Reject reuse of one historical event across multiple exact GTFS visits. |
| Conflicting or unresolved station identifiers | Do not assign a station match from a conflicting/non-unique mapping. No fuzzy station-name fallback is used. |
| Unmatched or additional historical service | Retain separately with source identifiers and diagnostic reason. Do not force it onto an existing scheduled trip. |
| Origin/terminus event absent | Allow legitimately absent historical planned arrival/departure fields; do not fabricate a matching timestamp from the other event. Required journey events still need usable observations. |
| Times beyond midnight | Preserve GTFS hours ≥24 and the historical timestamp's calendar date. Compare offsets from the operating date; never wrap modulo 24 hours. |
| Transfer-rule selection | Match trip/route constraints, station or platform scope, and active `service_id`; choose the most specific applicable rule. Exclude conflicting top-priority meanings. |
| Transfer types | Retain only explicit applicable `transfer_type=2` rules with a stated `min_transfer_time` for this baseline. Do not treat missing rules as zero-minute transfers. |

Supporting every GTFS transfer type is **not required for this phase**. Guaranteed connections, prohibited transfers, and in-seat continuations have different semantics and must not be converted into ordinary walking transfers to increase candidate counts. The current conservative scope is sufficient for technical feasibility evidence. Future expansion should be evaluated as a separate version.

The dataset's distinction between actual, forecast, estimated, and unknown times is documented in the [official historical-data description](https://opentransportdata.swiss/en/cookbook/historic-and-statistics-cookbook/actual-data/). Transfer semantics and precedence are described in the [GTFS reference](https://gtfs.org/documentation/schedule/reference/#transferstxt); the Swiss validity extension is described in the [service_id extension documentation](https://opentransportdata.swiss/en/cookbook/timetable-cookbook/gtfs/gtfs-changes-transfers-txt/).

## 6. Experimental version preservation

The baseline preservation directory is `experiments/data_validation_v1_20260917/`. It contains copies of this report, the data-processing scripts, tests, dependency declaration, processed input tables, existing validation outputs, and a recorded test-result summary. Files retain their project-relative paths inside the snapshot.

`manifest.json` identifies the feed version, operating date, scope, snapshot files, original input locations, byte sizes, and SHA-256 hashes. `verify_manifest.py` checks both the copied files and retained external inputs before a later comparison. The large raw GTFS and IST files remain at their original versioned paths rather than being duplicated in the snapshot. **The snapshot therefore depends on retaining those raw inputs; it is not a standalone data archive.** Hashes detect changes but do not provide a backup or certify official source authenticity.

| Artifact | Project-relative location |
| --- | --- |
| English report | `docs/data_validation_report_v1.md` |
| GTFS source archive | `data/raw/gtfs/gtfs_fp2026_20260916.zip` |
| Extracted GTFS used by the audit | `data/raw/gtfs/gtfs_fp2026_20260916/` |
| Historical observations | `data/raw/gtfs/istdaten/2026-09-17_istdaten.csv` |
| Active trips and station timetable inputs | `data/processed/gtfs/` |
| Main validation script | `src/data/validate_delay_links.py` |
| Processing scripts | `src/data/*.py` |
| Tests | `tests/test_*.py` |
| Dependency declaration | `requirements.txt` |
| Existing quantitative outputs | `outputs/delay_linkage/20260917/` |
| Earlier input inspection and quality evidence | `outputs/gtfs_inspection/20260916/`, `outputs/data_quality/20260917/` |
| Preserved experiment metadata and copies | `experiments/data_validation_v1_20260917/` |

The main output set comprises:

- `summary.json`: aggregate linkage, coverage, and replay counts.
- `matched_station_events.csv`: 4,381 scheduled station visits with historical fields, source record references, and usability labels.
- `schedule_mismatches.csv`: 18 planned-time-conflict records.
- `unmatched_ist_events.csv`: 74 unassigned historical records across all three stations.
- `candidate_routes.csv`: 271 planned journeys, transfer constraints, and historical replay outcomes.
- `report.md`: the original detailed validation report.

**Recorded test result:** the existing and newly added unit tests passed, **28 tests in total**, using `/opt/anaconda3/bin/python3 -m unittest discover -s tests`. This result comes from the earlier completed validation run in this task; report preparation does not rerun the experiment or tests. The preserved test-result record explicitly identifies that provenance rather than claiming a new execution.

The recorded validation runtime was Python 3.12.7 and pandas 2.2.3, using `/opt/anaconda3/bin/python3`. The project dependency declaration is `pandas>=2.0`; it is not a complete environment lock. The recorded versions should be used for the closest reproduction.

### Later reproduction and comparison

These commands are instructions for a future run, not additional experiments executed for this report. From the project root, first check preserved hashes:

```sh
/opt/anaconda3/bin/python3 experiments/data_validation_v1_20260917/verify_manifest.py
```

To use the preserved code and processed inputs, run from the snapshot directory while explicitly locating the retained raw inputs in the project. Write results to a new directory so the baseline outputs remain unchanged:

```sh
cd experiments/data_validation_v1_20260917
/opt/anaconda3/bin/python3 -m unittest discover -s tests
/opt/anaconda3/bin/python3 src/data/validate_delay_links.py \
  --date 20260917 \
  --feed ../../data/raw/gtfs/gtfs_fp2026_20260916 \
  --ist ../../data/raw/gtfs/istdaten/2026-09-17_istdaten.csv \
  --output ../../outputs/delay_linkage/20260917_reproduction
```

Compare strict-match counts, conflict records, journey identifiers, transfer-rule references, and replay categories against the preserved baseline. Absolute path strings in JSON summaries may differ between machines; substantive comparison should use identifiers, dates, values, and counts. Later operating days, feed versions, transfer policies, or candidate scopes must receive distinct experiment identifiers.

## 7. Interpretation and limitations

The validated contribution is a reproducible linkage-and-replay baseline. The results support proceeding with research on explainable and reliable transit routing within the stated constraints.

They do not establish actual platforms: all matched historical SLOIDs at the three stations resolve only to station level. Transfer calculations therefore use scheduled platforms. Nor does the audit verify every intermediate stop, complete vehicle trajectories, all partial cancellations, or diversions between the required journey events.

The selected date does not involve a daylight-saving transition. General use across such transitions requires explicit timezone and ambiguous-time handling beyond this baseline's local operating-day offset comparison.

One operating day cannot support stable missed-connection probabilities, seasonal conclusions, or out-of-sample reliability claims. Historical timestamps are retrospective evaluation data, not information that would have been available before travel. Future predictive evaluations should separate dates for training and testing and preserve relevant within-journey and within-day dependencies when simulating delays.

**Baseline conclusion:** 99.50% strict planned-time matching, 271 scheduled candidates, and seven quantified transfer-time shortfalls provide bounded technical feasibility evidence for this single-day Bern–Olten–Zürich HB experiment. The fixed processing rules and preserved artifacts provide the basis for later controlled comparisons.
