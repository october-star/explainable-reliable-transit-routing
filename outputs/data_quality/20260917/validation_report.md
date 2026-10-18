# Timetable Data Quality Report

Automatic verdict: **WARN**. Manual sample review: **PENDING**.

Service date: 20260917. Timetable records: 3,569.
Sample: 15 distinct trips; random seed: 42.

FAIL means a required consistency check failed. WARN requires review and may reflect valid GTFS modeling. PASS means the implemented automatic checks passed; it does not certify actual operation.

| Check | Status | Affected | Checked | Explanation |
| --- | --- | ---: | ---: | --- |
| nonempty_timetable | PASS | 0 | 1 | The extracted timetable must contain records. |
| service_date_labels | PASS | 0 | 3569 | Every service_date must equal the requested GTFS operating date. |
| missing.trip_id | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.stop_id | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.service_id | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.route_id | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.station_stop_id | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.route_short_name | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.platform_code | WARN | 1 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.stop_name | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.arrival_time | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| missing.departure_time | PASS | 0 | 3569 | Blank values are reported without modifying or imputing source data. |
| format.arrival_time | PASS | 0 | 3569 | Valid GTFS time required when present; hours >=24 are supported. |
| derived.arrival_seconds | PASS | 0 | 3569 | When supplied, seconds must agree with original time strings; missing times require blank seconds. |
| format.departure_time | PASS | 0 | 3569 | Valid GTFS time required when present; hours >=24 are supported. |
| derived.departure_seconds | PASS | 0 | 3569 | When supplied, seconds must agree with original time strings; missing times require blank seconds. |
| station_coverage.Zürich HB | PASS | 0 | 1926 | At least one valid arrival/departure pair required; valid pairs found: 1926. |
| station_coverage.Bern | PASS | 0 | 1643 | At least one valid arrival/departure pair required; valid pairs found: 1643. |
| expected_station_names | PASS | 0 | 3569 | Only the two target stations are expected. |
| frequency_templates | PASS | 0 | 3569 | Frequency template times need expansion before interpretation as individual departures. |
| extracted.valid_sequence | PASS | 0 | 3569 | Sequences must be nonnegative integers. |
| extracted.unique_trip_sequence | PASS | 0 | 3569 | Duplicate numeric (trip_id, stop_sequence) keys; repeated visits with different sequences are allowed. |
| extracted.source_row_order | PASS | 0 | 3425 | Trips with out-of-order CSV records. Sort numerically by stop_sequence before routing. |
| extracted.chronology | PASS | 0 | 3569 | Decreasing known arrival/departure times after sorting by sequence. Sequence gaps are allowed. |
| feed_date_coverage | PASS | 0 | 1 | Feed coverage should be available and contain the target date. |
| original_trip_membership | PASS | 0 | 3425 | Every extracted trip_id must exist unchanged in original trips.txt. |
| original_service_active | PASS | 0 | 3425 | Original service_id must be active after applying weekly calendars and target-date exceptions. |
| source.trip_metadata | PASS | 0 | 3569 | Service, route, and original-trip metadata must agree with the original trip_id. |
| source.route_metadata | PASS | 0 | 3569 | Route names and types must agree with original routes.txt. |
| source.rail_route_type | PASS | 0 | 3569 | Original route types must be 2 or 100-117. |
| source.stop_metadata | PASS | 0 | 3569 | Original stop IDs and station/platform metadata must agree with stops.txt. |
| source.station_ancestry | PASS | 0 | 3569 | Follow original parent_station links to the expected named station. |
| sample_size | PASS | 0 | 15 | Sample 10-20 distinct trips when available; never duplicate trips to fill the sample. |
| sample.original_stop_times | PASS | 0 | 15 | Compare sampled extracted IDs, sequences, and arrival/departure strings with the original ZIP. |
| sample_full_trip.valid_sequence | PASS | 0 | 185 | Sequences must be nonnegative integers. |
| sample_full_trip.unique_trip_sequence | PASS | 0 | 185 | Duplicate numeric (trip_id, stop_sequence) keys; repeated visits with different sequences are allowed. |
| sample_full_trip.source_row_order | PASS | 0 | 15 | Trips with out-of-order CSV records. Sort numerically by stop_sequence before routing. |
| sample_full_trip.chronology | PASS | 0 | 185 | Decreasing known arrival/departure times after sorting by sequence. Sequence gaps are allowed. |

## Sample review

Open sample_trips.csv and inspect each sampled trip, station, platform, and planned time. source_time_match records automatic agreement with the original GTFS rows. Set manual_review_status and reviewer_notes after human review. sample_source_stop_times.csv contains the complete original stop sequence for sampled trips.

## Interpretation and limits

The service calendar is recomputed from the ZIP. Source trip, route, and stop metadata are checked for all extracted rows. Full-trip sequence checks are limited to sampled trips; the extracted two-station subset cannot establish sequence integrity for all intermediate stops. Sequence gaps and times beyond midnight are allowed. Missing platform labels and route short names are reported as warnings. No external timetable or observed operations are verified. This does not check whether every expected station visit was extracted.
