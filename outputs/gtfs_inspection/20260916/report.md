# GTFS Step 1 Inspection Report

Inspected at (UTC): 2026-10-15T19:42:42.660373+00:00

## Results

- Version: `20260916`; coverage: `20251214` to `20261212` (inclusive).
- Covers target date `20260917`: **yes**.
- Active service IDs on the target date: **9,463**; matching trip records: **218,477**; matching stop-time records: **3,086,880**.
- Target-date counts use calendar date ranges and weekday flags, then apply calendar_dates additions (1) and removals (2). Frequency-based services are not expanded, so trip record counts do not equal actual departure counts.
- All extracted files match the ZIP member sizes and CRCs. Issue count from the implemented checks: **0** (see scope below).

## Source and Files

[Official dataset page](https://data.opentransportdata.swiss/en/dataset/timetable-2026-gtfs2020). This script checks a user-supplied local ZIP without downloading or verifying official checksums. SHA-256 identifies the local file contents.

- Source ZIP: `/Users/octobercity/Desktop/Bern/study/2026 Fall/Urban Computing/explainable-reliable-transit-routing/data/raw/gtfs/gtfs_fp2026_20260916.zip`
- Extraction directory: `/Users/octobercity/Desktop/Bern/study/2026 Fall/Urban Computing/explainable-reliable-transit-routing/data/raw/gtfs/gtfs_fp2026_20260916`
- SHA-256: `3efd9266655f60d5f026132d1331046274dbf872344bfc01a564b849caa1c9f9`
- ZIP size: 254,384,313 bytes (242.60 MiB).
- Total extracted size: 3,960,729,542 bytes (3.689 GiB).

Row counts exclude headers. Sizes refer to extracted files. All rows are parsed as UTF-8 CSV, with an optional BOM.

| File | Purpose | Data rows | Fields | Size (MiB) |
| --- | --- | ---: | ---: | ---: |
| `agency.txt` | Transit agencies | 474 | 6 | 0.037 |
| `routes.txt` | Route names and transport types | 5,176 | 6 | 0.212 |
| `trips.txt` | Trips and service IDs | 2,236,815 | 9 | 313.666 |
| `stops.txt` | Stops, platforms, and parent stations | 104,269 | 9 | 12.925 |
| `calendar.txt` | Regular service dates | 83,204 | 10 | 4.950 |
| `calendar_dates.txt` | Service date exceptions | 10,997,812 | 3 | 283.801 |
| `transfers.txt` | Transfer rules | 1,046,400 | 9 | 142.554 |
| `feed_info.txt` | Feed version and coverage dates | 1 | 6 | 0.000 |
| `frequencies.txt` | Frequency-based services | 1,894 | 5 | 0.108 |
| `stop_times.txt` | Scheduled arrivals, departures, and stop sequences | 36,233,985 | 7 | 3,018.993 |

## Field Checks

Actual fields and empty-cell counts are listed below. Empty values are not necessarily errors; required and conditionally required rules determine validity. The seven requested files and their expected core columns have been checked.

### agency.txt

- Fields: `agency_id`, `agency_name`, `agency_url`, `agency_timezone`, `agency_lang`, `agency_phone`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: `agency_phone` = 473.

### routes.txt

- Fields: `route_id`, `agency_id`, `route_short_name`, `route_long_name`, `route_desc`, `route_type`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: `route_long_name` = 5,176.

### trips.txt

- Fields: `route_id`, `service_id`, `trip_id`, `trip_headsign`, `trip_short_name`, `direction_id`, `block_id`, `original_trip_id`, `hints`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: `block_id` = 1,795,281; `original_trip_id` = 164,710; `hints` = 113,809.

### stops.txt

- Fields: `stop_id`, `stop_name`, `stop_lat`, `stop_lon`, `location_type`, `parent_station`, `platform_code`, `original_stop_id`, `didok`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: `location_type` = 68,740; `parent_station` = 35,530; `platform_code` = 90,609; `original_stop_id` = 2,799.

### calendar.txt

- Fields: `service_id`, `monday`, `tuesday`, `wednesday`, `thursday`, `friday`, `saturday`, `sunday`, `start_date`, `end_date`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: none.

### calendar_dates.txt

- Fields: `service_id`, `date`, `exception_type`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: none.

### transfers.txt

- Fields: `from_stop_id`, `to_stop_id`, `from_route_id`, `to_route_id`, `from_trip_id`, `to_trip_id`, `transfer_type`, `min_transfer_time`, `service_id`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: `from_route_id` = 108,057; `to_route_id` = 108,057; `from_trip_id` = 108,057; `to_trip_id` = 108,057; `min_transfer_time` = 270,779; `service_id` = 775,913.

### feed_info.txt

- Fields: `feed_publisher_name`, `feed_publisher_url`, `feed_lang`, `feed_start_date`, `feed_end_date`, `feed_version`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: none.

### frequencies.txt

- Fields: `trip_id`, `start_time`, `end_time`, `headway_secs`, `exact_times`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: none.

### stop_times.txt

- Fields: `trip_id`, `arrival_time`, `departure_time`, `stop_id`, `stop_sequence`, `pickup_type`, `drop_off_type`.
- Missing expected fields: none.
- Duplicate header fields: none.
- Empty cells: none.

## Feed Information and Target-Date Service

| Field | Value |
| --- | --- |
| `feed_publisher_name` | `SBB` |
| `feed_publisher_url` | `https://sbb.ch` |
| `feed_lang` | `DE` |
| `feed_start_date` | `20251214` |
| `feed_end_date` | `20261212` |
| `feed_version` | `20260916` |

| Target-date statistic | Count |
| --- | ---: |
| Services active in the regular calendar | 45,534 |
| Addition exception records | 95 |
| Removal exception records | 36,166 |
| Active service IDs after exceptions | 9,463 |
| Matching trip records | 218,477 |
| Matching stop-time records | 3,086,880 |

Calendar date ranges: `{"calendar_start_min": "20251214", "calendar_end_max": "20261212", "exception_date_min": "20251214", "exception_date_max": "20261212"}`.

## Integrity and Data Characteristics

Checks cover CSV row widths; core required values; primary-key uniqueness for agencies, stops, routes, trips, and calendar services; route-to-agency, trip-to-route/service, stop-time-to-trip/stop, stop-to-parent-station, frequency-to-trip, and transfer-to-stop references; calendar dates and weekday flags; exception dates and types; required stop coordinates; time formats and arrival/departure ordering at each stop; and nonnegative integer stop_sequence values.

No issues were found by the implemented checks.

Raw category values and time statistics are shown below. Transport types retain the original provider codes.

```json
{
  "stops.txt": {
    "0": 68740,
    "1": 35529
  },
  "routes.txt": {
    "109": 213,
    "117": 111,
    "900": 51,
    "106": 417,
    "102": 60,
    "103": 47,
    "101": 48,
    "105": 7,
    "107": 10,
    "100": 1,
    "401": 2,
    "715": 79,
    "700": 3431,
    "1500": 7,
    "702": 14,
    "705": 208,
    "202": 1,
    "710": 2,
    "1400": 53,
    "116": 13,
    "1300": 296,
    "1303": 2,
    "1000": 103
  },
  "calendar_dates.txt": {
    "2": 10670094,
    "1": 327718
  },
  "stop_times.txt": {
    "arrival_time_over_24h": 1537513,
    "arrival_time_max_seconds": 171720,
    "departure_time_over_24h": 1541666,
    "departure_time_max_seconds": 171720
  }
}
```

GTFS permits hours of 24 or more for times after midnight. These records are counted separately, not treated as errors. Empty arrival_time/departure_time values are counted without evaluating their conditional requirements. Date and time interpretation follows the [GTFS reference](https://gtfs.org/documentation/schedule/reference/).

Scope limitations: this report is not a complete GTFS compliance certification. Composite-key uniqueness, consecutive-stop chronology, all enum and conditional requirements, and transfer semantics are not checked. Frequencies are not expanded. The local archive has not been verified against the official source online.

## Reproduction

Run from the project root. All arguments are optional and have project-relative defaults. Existing extracted files are reused after size and CRC checks; mismatching files are not overwritten:

```sh
python3 src/inspect_gtfs.py \
  --archive data/raw/gtfs/gtfs_fp2026_20260916.zip \
  --extract-to data/raw/gtfs/gtfs_fp2026_20260916_recheck \
  --output outputs/gtfs_inspection/20260916_recheck \
  --date 20260917
```

Detailed machine-readable results are saved alongside this report in `inspection.json`, including per-file sizes, CRC values, field lists, empty-cell counts, and check results.
