"""Validate extracted station timetables and prepare reproducible spot checks.

Run manually from the project root:
    python3 src/data/validate_timetable.py

Checks use the original ZIP to recompute active services and verify trip,
route, and station metadata. A seeded sample of 10-20 distinct trips is
compared with original stop_times using Pandas chunks. The full stop_times
table is scanned, but only sampled trips are retained in memory.

Automatic checks establish consistency with the supplied static GTFS feed,
not actual operations or agreement with an external journey planner.
Unsorted CSV rows are warnings: GTFS order is defined by stop_sequence.
Sequence gaps are expected after filtering to two stations. Times beyond
24:00:00 belong to the same service day and are not errors. Missing platform
labels are warnings, since a generic stop record may have no platform label.
Sample rows remain pending human review even when source comparisons pass.
"""

import argparse
import csv
import json
import random
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if __package__:
    from .extract_stations import TARGET_STATIONS, normalize_name, station_root
    from .extract_timetable import time_seconds
    from .filter_active_trips import (DEFAULT_ARCHIVE, DEFAULT_OUTPUT_DIR, RAIL_ROUTE_TYPES,
                                    index_members, parse_date, read_table, resolve_archive,
                                    select_services, read_feed_info)
else:
    from extract_stations import TARGET_STATIONS, normalize_name, station_root
    from extract_timetable import time_seconds
    from filter_active_trips import (DEFAULT_ARCHIVE, DEFAULT_OUTPUT_DIR, RAIL_ROUTE_TYPES,
                                   index_members, parse_date, read_table, resolve_archive,
                                   select_services, read_feed_info)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ('trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time',
            'service_date', 'service_id', 'route_id', 'route_type', 'target_station',
            'station_stop_id')
SOURCE_TIME_FIELDS = ('trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time')


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, severity, affected, checked, explanation):
        self.rows.append({'check': name, 'status': severity if affected else 'PASS',
                          'affected': int(affected), 'checked': int(checked),
                          'explanation': explanation})

    @property
    def verdict(self):
        states = {row['status'] for row in self.rows}
        return 'FAIL' if 'FAIL' in states else 'WARN' if 'WARN' in states else 'PASS'


def read_result(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(REQUIRED) <= set(fields):
            raise ValueError(f'Invalid headers or missing required columns in {path}.')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Timetable contains malformed CSV rows.')
    return rows, fields


def seconds_or_none(value):
    try:
        return time_seconds(value)
    except ValueError:
        return None


def sequence_checks(rows, checks, prefix):
    groups = defaultdict(list)
    invalid = 0
    for row in rows:
        sequence = row['stop_sequence']
        if not sequence.isascii() or not sequence.isdigit():
            invalid += 1
            continue
        groups[row['trip_id']].append((int(sequence), row))
    duplicates = unordered = backwards = 0
    for group in groups.values():
        values = [number for number, _ in group]
        duplicates += len(values) - len(set(values))
        unordered += int(values != sorted(values))
        ordered = sorted(group, key=lambda pair: pair[0])
        last_time = None
        for _, row in ordered:
            # Track all available times, including across blank intermediate values.
            for field in ('arrival_time', 'departure_time'):
                value = seconds_or_none(row[field])
                if value is not None:
                    backwards += int(last_time is not None and value < last_time)
                    last_time = value
    checks.add(f'{prefix}.valid_sequence', 'FAIL', invalid, len(rows), 'Sequences must be nonnegative integers.')
    checks.add(f'{prefix}.unique_trip_sequence', 'FAIL', duplicates, len(rows),
               'Duplicate numeric (trip_id, stop_sequence) keys; repeated visits with different sequences are allowed.')
    checks.add(f'{prefix}.source_row_order', 'WARN', unordered, len(groups),
               'Trips with out-of-order CSV records. Sort numerically by stop_sequence before routing.')
    checks.add(f'{prefix}.chronology', 'FAIL', backwards, len(rows),
               'Decreasing known arrival/departure times after sorting by sequence. Sequence gaps are allowed.')


def evaluate_rows(rows, target):
    checks = Checks()
    n = len(rows)
    checks.add('nonempty_timetable', 'FAIL', int(n == 0), 1, 'The extracted timetable must contain records.')
    checks.add('service_date_labels', 'FAIL', sum(row['service_date'] != target.strftime('%Y%m%d') for row in rows),
               n, 'Every service_date must equal the requested GTFS operating date.')
    for field in ('trip_id', 'stop_id', 'service_id', 'route_id', 'station_stop_id',
                  'route_short_name', 'platform_code', 'stop_name', 'arrival_time', 'departure_time'):
        severity = 'WARN' if field in ('route_short_name', 'platform_code', 'arrival_time', 'departure_time') else 'FAIL'
        checks.add(f'missing.{field}', severity, sum(not row.get(field, '').strip() for row in rows), n,
                   'Blank values are reported without modifying or imputing source data.')
    for field in ('arrival_time', 'departure_time'):
        checks.add(f'format.{field}', 'FAIL',
                   sum(bool(row[field]) and seconds_or_none(row[field]) is None for row in rows), n,
                   'Valid GTFS time required when present; hours >=24 are supported.')
        derived = field.replace('_time', '_seconds')
        errors = 0
        for row in rows:
            if derived in row:
                value = seconds_or_none(row[field])
                errors += row[derived] != (str(value) if value is not None else '')
        checks.add(f'derived.{derived}', 'FAIL', errors, n,
                   'When supplied, seconds must agree with original time strings; missing times require blank seconds.')
    for station in TARGET_STATIONS:
        group = [row for row in rows if normalize_name(row['target_station']) == normalize_name(station)]
        valid = [row for row in group if seconds_or_none(row['arrival_time']) is not None
                 and seconds_or_none(row['departure_time']) is not None
                 and seconds_or_none(row['arrival_time']) <= seconds_or_none(row['departure_time'])]
        checks.add(f'station_coverage.{station}', 'FAIL', int(not valid), len(group),
                   f'At least one valid arrival/departure pair required; valid pairs found: {len(valid)}.')
    checks.add('expected_station_names', 'FAIL',
               sum(normalize_name(row['target_station']) not in {normalize_name(s) for s in TARGET_STATIONS} for row in rows),
               n, 'Only the two target stations are expected.')
    checks.add('frequency_templates', 'WARN', sum(row.get('is_frequency_based') == '1' for row in rows), n,
               'Frequency template times need expansion before interpretation as individual departures.')
    sequence_checks(rows, checks, 'extracted')
    return checks


def source_checks(feed, members, rows, target, checks):
    """Validate against original service calendars, trip records, routes, and stops."""
    active, calendar_stats = select_services(feed, members, target)
    try:
        info = read_feed_info(feed, members, target)
        checks.add('feed_date_coverage', 'WARN', int(not info.get('coverage_verified')), 1,
                   'Feed coverage should be available and contain the target date.')
    except ValueError as error:
        checks.add('feed_date_coverage', 'FAIL', 1, 1, str(error))
    wanted = {row['trip_id'] for row in rows}
    original_trips = {}
    for row in read_table(feed, members, 'trips.txt', ('trip_id', 'service_id', 'route_id')):
        if row['trip_id'] in wanted:
            if row['trip_id'] in original_trips:
                raise ValueError(f'Duplicate source trip_id: {row["trip_id"]}')
            original_trips[row['trip_id']] = row
    routes = {row['route_id']: row for row in read_table(feed, members, 'routes.txt', ('route_id', 'route_type'))}
    stops = {row['stop_id']: row for row in read_table(feed, members, 'stops.txt', ('stop_id',))}
    checks.add('original_trip_membership', 'FAIL', len(wanted - original_trips.keys()), len(wanted),
               'Every extracted trip_id must exist unchanged in original trips.txt.')
    checks.add('original_service_active', 'FAIL',
               sum(row['service_id'] not in active for row in original_trips.values()), len(original_trips),
               'Original service_id must be active after applying weekly calendars and target-date exceptions.')
    bad_trip = bad_route = bad_rail = bad_stop = bad_parent = 0
    root_cache = {}
    for row in rows:
        trip = original_trips.get(row['trip_id'])
        if trip is not None:
            bad_trip += any(row.get(field, '') != trip.get(field, '')
                            for field in ('service_id', 'route_id', 'original_trip_id') if field in row)
            route = routes.get(trip['route_id'])
            if route is None:
                bad_route += 1
                bad_rail += 1
            else:
                bad_route += any(row.get(field, '') != route.get(field, '')
                                 for field in ('route_type', 'route_short_name', 'route_desc') if field in row)
                bad_rail += not (route['route_type'].isdigit() and int(route['route_type']) in RAIL_ROUTE_TYPES)
        stop = stops.get(row['stop_id'])
        if stop is None:
            bad_stop += 1
            bad_parent += 1
            continue
        bad_stop += any(row.get(field, '') != stop.get(field, '') for field in
                        ('stop_name', 'platform_code', 'parent_station', 'location_type', 'original_stop_id') if field in row)
        if row['stop_id'] not in root_cache:
            try:
                root_cache[row['stop_id']] = station_root(row['stop_id'], stops)
            except ValueError:
                root_cache[row['stop_id']] = None
        root = root_cache[row['stop_id']]
        bad_parent += (root is None or root != row['station_stop_id']
                       or normalize_name(stops[root]['stop_name']) != normalize_name(row['target_station']))
    for name, count, explanation in (
            ('trip_metadata', bad_trip, 'Service, route, and original-trip metadata must agree with the original trip_id.'),
            ('route_metadata', bad_route, 'Route names and types must agree with original routes.txt.'),
            ('rail_route_type', bad_rail, 'Original route types must be 2 or 100-117.'),
            ('stop_metadata', bad_stop, 'Original stop IDs and station/platform metadata must agree with stops.txt.'),
            ('station_ancestry', bad_parent, 'Follow original parent_station links to the expected named station.')):
        checks.add(f'source.{name}', 'FAIL', count, len(rows), explanation)
    return calendar_stats


def sample_checks(feed, members, rows, sample_size, seed, chunksize, checks):
    candidates = sorted({row['trip_id'] for row in rows if row['trip_id']})
    sampled = sorted(random.Random(seed).sample(candidates, min(sample_size, len(candidates))))
    checks.add('sample_size', 'WARN', int(len(sampled) < 10), len(sampled),
               'Sample 10-20 distinct trips when available; never duplicate trips to fill the sample.')
    wanted = set(sampled)
    original = []
    if wanted:
        if 'stop_times.txt' not in members:
            raise ValueError('Missing stop_times.txt.')
        with feed.open(members['stop_times.txt']) as binary:
            with pd.read_csv(binary, encoding='utf-8-sig', dtype=str, na_filter=False,
                    keep_default_na=False, usecols=list(SOURCE_TIME_FIELDS), chunksize=chunksize) as reader:
                scanned = 0
                for chunk in reader:
                    original.extend(chunk.loc[chunk['trip_id'].isin(wanted)].to_dict('records'))
                    scanned += len(chunk)
                    if scanned % (chunksize * 10) == 0:
                        print(f'Sample reference scan: {scanned:,} stop-time rows', flush=True)
    reference = defaultdict(list)
    for row in original:
        reference[(row['trip_id'], row['stop_sequence'])].append(row)
    review = []
    mismatch = 0
    for row in rows:
        if row['trip_id'] not in wanted:
            continue
        matches = reference.get((row['trip_id'], row['stop_sequence']), [])
        same = len(matches) == 1 and all(row[field] == matches[0][field] for field in SOURCE_TIME_FIELDS)
        mismatch += not same
        review.append({**row, 'source_time_match': 'PASS' if same else 'FAIL',
                       'manual_review_status': 'PENDING', 'reviewer_notes': ''})
    checks.add('sample.original_stop_times', 'FAIL', mismatch, len(review),
               'Compare sampled extracted IDs, sequences, and arrival/departure strings with the original ZIP.')
    sequence_checks(original, checks, 'sample_full_trip')
    return sampled, review, original


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output, checks, rows, fields, sampled, review, original, metadata):
    output.mkdir(parents=True, exist_ok=True)
    metadata.update({'automatic_verdict': checks.verdict, 'manual_review_status': 'PENDING',
                     'row_count': len(rows), 'sampled_trip_ids': sampled, 'checks': checks.rows})
    lines = ['# Timetable Data Quality Report', '',
             f'Automatic verdict: **{checks.verdict}**. Manual sample review: **PENDING**.', '',
             f"Service date: {metadata['service_date']}. Timetable records: {len(rows):,}.",
             f"Sample: {len(sampled)} distinct trips; random seed: {metadata['seed']}.", '',
             'FAIL means a required consistency check failed. WARN requires review and may reflect valid GTFS modeling. '
             'PASS means the implemented automatic checks passed; it does not certify actual operation.', '',
             '| Check | Status | Affected | Checked | Explanation |',
             '| --- | --- | ---: | ---: | --- |']
    for check in checks.rows:
        lines.append('| ' + ' | '.join(str(check[key]).replace('|', '\\|').replace('\n', ' ')
                                      for key in ('check', 'status', 'affected', 'checked', 'explanation')) + ' |')
    lines += ['', '## Sample review', '',
              'Open sample_trips.csv and inspect each sampled trip, station, platform, and planned time. '
              'source_time_match records automatic agreement with the original GTFS rows. '
              'Set manual_review_status and reviewer_notes after human review. '
              'sample_source_stop_times.csv contains the complete original stop sequence for sampled trips.', '',
              '## Interpretation and limits', '',
              'The service calendar is recomputed from the ZIP. Source trip, route, and stop metadata are checked '
              'for all extracted rows. Full-trip sequence checks are limited to sampled trips; the extracted '
              'two-station subset cannot establish sequence integrity for all intermediate stops. '
              'Sequence gaps and times beyond midnight are allowed. Missing platform labels and route short '
              'names are reported as warnings. No external timetable or observed operations are verified. '
              'This does not check whether every expected station visit was extracted.', '']
    # Stage all artifacts before replacing previous results.
    with tempfile.TemporaryDirectory(dir=output, prefix='.validation-') as staging:
        stage = Path(staging)
        write_csv(stage / 'quality_checks.csv', checks.rows,
                  ('check', 'status', 'affected', 'checked', 'explanation'))
        write_csv(stage / 'sample_trips.csv', review, fields + ['source_time_match', 'manual_review_status', 'reviewer_notes'])
        write_csv(stage / 'sample_source_stop_times.csv', original, SOURCE_TIME_FIELDS)
        (stage / 'validation_summary.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        (stage / 'validation_report.md').write_text('\n'.join(lines), encoding='utf-8')
        for path in stage.iterdir():
            path.replace(output / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE, help='Original GTFS ZIP')
    parser.add_argument('--timetable', type=Path, help='Defaults to data/processed/gtfs/scheduled_timetable_DATE.csv')
    parser.add_argument('--date', default='20260917', help='GTFS service date')
    parser.add_argument('--output-dir', type=Path, help='Defaults to outputs/data_quality/DATE')
    parser.add_argument('--sample-size', type=int, choices=range(10, 21), default=15, help='Distinct trips to sample')
    parser.add_argument('--seed', type=int, default=42, help='Reproducible sampling seed')
    parser.add_argument('--chunksize', type=int, default=500000, help='Rows per source stop_times chunk')
    args = parser.parse_args()
    try:
        if args.chunksize <= 0:
            raise ValueError('--chunksize must be positive.')
        target = parse_date(args.date)
        archive = resolve_archive(args.archive)
        timetable = (args.timetable or DEFAULT_OUTPUT_DIR / f'scheduled_timetable_{target:%Y%m%d}.csv').expanduser().resolve()
        output = (args.output_dir or PROJECT_ROOT / 'outputs/data_quality' / target.strftime('%Y%m%d')).expanduser().resolve()
        artifact_names = ('quality_checks.csv', 'sample_trips.csv', 'sample_source_stop_times.csv',
                          'validation_summary.json', 'validation_report.md')
        if any(output / name in (archive, timetable) for name in artifact_names):
            raise ValueError('Output files must not overwrite inputs.')
        rows, fields = read_result(timetable)
        checks = evaluate_rows(rows, target)
        with zipfile.ZipFile(archive) as feed:
            members = index_members(feed)
            print('Checking original calendars, trips, routes, and stops...', flush=True)
            calendar_stats = source_checks(feed, members, rows, target, checks)
            print('Comparing sampled trips with original stop_times...', flush=True)
            sampled, review, original = sample_checks(feed, members, rows, args.sample_size,
                                                      args.seed, args.chunksize, checks)
        metadata = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'archive': str(archive),
                    'timetable': str(timetable), 'service_date': target.strftime('%Y%m%d'),
                    'seed': args.seed, 'requested_sample_size': args.sample_size,
                    'service_selection': calendar_stats}
        write_reports(output, checks, rows, fields, sampled, review, original, metadata)
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(f'Automatic verdict: {checks.verdict}; manual sample review: PENDING')
    print(f'Reports: {output}')
    return 1 if checks.verdict == 'FAIL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
