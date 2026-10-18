"""Extract target-station stop times for active rail trips using Pandas chunks.

Run from the project root:
    python3 src/data/extract_timetable.py
    python3 src/data/extract_timetable.py --chunksize 250000

Inputs are the original GTFS ZIP and the CSV outputs of Steps 2 and 3.
Both trip_id and stop_id must match. IDs and time strings remain unchanged;
original_stop_id and original_trip_id are metadata, never replacement keys.
Times of 24 hours or more remain on the supplied GTFS service date. Derived
seconds are offsets from the service-day origin, not Unix timestamps.
Blank times remain blank; no interpolation is performed. Frequency templates
retain is_frequency_based and are not expanded into individual departures.

The output contains visits to either target station, including repeated visits.
It is not a list restricted to trains calling at both stations. Source row order
is preserved. Each filtered chunk is written immediately, without concatenating
the complete stop_times table. Memory includes one chunk, input lookup tables,
and keys for selected records used to detect duplicates across chunk boundaries.

Requires Pandas. Importing this module does not execute the extraction.
"""

import argparse
import csv
import io
import json
import re
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if __package__:
    from .filter_active_trips import DEFAULT_ARCHIVE, DEFAULT_OUTPUT_DIR, index_members, parse_date, resolve_archive
else:
    from filter_active_trips import DEFAULT_ARCHIVE, DEFAULT_OUTPUT_DIR, index_members, parse_date, resolve_archive


STOP_TIME_REQUIRED = ('trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time')
STOP_TIME_OPTIONAL = ('pickup_type', 'drop_off_type', 'timepoint', 'stop_headsign',
                      'shape_dist_traveled', 'continuous_pickup', 'continuous_drop_off')
STATION_FIELDS = ('stop_id', 'target_station', 'station_stop_id', 'stop_name',
                  'location_type', 'effective_location_type', 'parent_station',
                  'platform_code', 'original_stop_id', 'stop_lat', 'stop_lon')
TRIP_FIELDS = ('trip_id', 'service_date', 'service_id', 'route_id', 'route_type',
               'route_desc', 'route_short_name', 'trip_short_name', 'trip_headsign',
               'direction_id', 'original_trip_id', 'is_frequency_based')
DERIVED_FIELDS = ('arrival_seconds', 'departure_seconds')
OUTPUT_FIELDS = (STOP_TIME_REQUIRED + STOP_TIME_OPTIONAL + STATION_FIELDS[1:]
                 + TRIP_FIELDS[1:] + DERIVED_FIELDS)


def check_header(fields, required, label):
    if not fields or len(fields) != len(set(fields)):
        raise ValueError(f'Empty or duplicate CSV headers in {label}.')
    missing = set(required) - set(fields)
    if missing:
        raise ValueError(f'Missing columns in {label}: {sorted(missing)}')


def load_lookup(path, fields, required, key):
    """Load small lookup tables as strings without coercing IDs or blank values."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream), [])
    check_header(header, required, str(path))
    frame = pd.read_csv(path, encoding='utf-8-sig', dtype=str, na_filter=False,
                        keep_default_na=False, usecols=[field for field in fields if field in header])
    if frame[key].str.strip().eq('').any() or frame[key].duplicated().any():
        raise ValueError(f'Empty or duplicate {key} values in {path}.')
    for field in fields:
        if field not in frame:
            frame[field] = ''
    return frame.loc[:, list(fields)]


def time_seconds(value):
    """Parse a GTFS time without wrapping at midnight or inventing missing times."""
    if value == '':
        return None
    if not re.fullmatch(r'[0-9]{1,}:[0-9]{2}:[0-9]{2}', value):
        raise ValueError(f'Invalid GTFS time: {value!r}')
    hours, minutes, seconds = map(int, value.split(':'))
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f'Invalid GTFS time: {value!r}')
    return hours * 3600 + minutes * 60 + seconds


def filter_chunk(chunk, stations, trips, stop_ids, trip_ids, seen_keys):
    """Filter before metadata joins; return only matched stop-time records."""
    mask = chunk['trip_id'].isin(trip_ids) & chunk['stop_id'].isin(stop_ids)
    selected = chunk.loc[mask].copy()
    if selected.empty:
        return selected
    for tid, sequence in zip(selected['trip_id'], selected['stop_sequence']):
        if not re.fullmatch(r'[0-9]+', sequence):
            raise ValueError(f'Invalid stop_sequence for trip {tid}: {sequence!r}')
        key = (tid, int(sequence))
        if key in seen_keys:
            raise ValueError(f'Duplicate selected (trip_id, stop_sequence): {key}')
        seen_keys.add(key)
    # many_to_one validation prevents lookup duplicates from multiplying rows.
    selected = selected.merge(stations, on='stop_id', how='left', sort=False, validate='many_to_one')
    selected = selected.merge(trips, on='trip_id', how='left', sort=False, validate='many_to_one')
    for prefix in ('arrival', 'departure'):
        selected[f'{prefix}_seconds'] = pd.array(
            [time_seconds(value) for value in selected[f'{prefix}_time']], dtype='Int64')
    invalid_order = (selected['arrival_seconds'].notna() & selected['departure_seconds'].notna()
                     & selected['arrival_seconds'].gt(selected['departure_seconds']))
    if invalid_order.any():
        raise ValueError('A selected stop time has arrival after departure.')
    for field in OUTPUT_FIELDS:
        if field not in selected:
            selected[field] = ''
    return selected.loc[:, list(OUTPUT_FIELDS)]


def check_trip_audit(trips_path, members, date_key):
    """When available, check Step 3 provenance against the current ZIP metadata."""
    audit = trips_path.with_suffix('.summary.json')
    if not audit.is_file():
        return {'status': 'not_available'}
    info = json.loads(audit.read_text(encoding='utf-8'))
    if info.get('service_date') != date_key:
        raise ValueError(f'Step 3 summary service date differs from {date_key}: {audit}')
    checked = []
    for name, expected in info.get('input_tables', {}).items():
        member = members.get(name)
        if member is None or expected.get('bytes') != member.file_size or expected.get('crc32') != f'{member.CRC:08x}':
            raise ValueError(f'Step 3 input metadata differs from the current ZIP: {name}')
        checked.append(name)
    return {'status': 'metadata_matched' if checked else 'date_only', 'tables_checked': checked}


def extract_timetable(archive, stations_path, trips_path, output, target, chunksize=500000):
    if chunksize <= 0:
        raise ValueError('--chunksize must be a positive integer.')
    archive = resolve_archive(archive)
    stations_path = Path(stations_path).expanduser().resolve()
    trips_path = Path(trips_path).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != '.csv':
        raise ValueError('--output must have a .csv extension.')
    audit_path = output.with_suffix('.summary.json')
    inputs = {archive, stations_path, trips_path, trips_path.with_suffix('.summary.json')}
    if output in inputs or audit_path in inputs:
        raise ValueError('Output paths must not overwrite input files.')
    date_key = target.strftime('%Y%m%d')
    stations = load_lookup(stations_path, STATION_FIELDS,
                           ('stop_id', 'target_station', 'station_stop_id'), 'stop_id')
    trips = load_lookup(trips_path, TRIP_FIELDS, ('trip_id', 'service_date'), 'trip_id')
    if stations.empty or stations['target_station'].str.strip().eq('').any():
        raise ValueError('The station lookup must contain records with nonempty target_station values.')
    if not trips['service_date'].eq(date_key).all():
        raise ValueError(f'All Step 3 rows must have service_date={date_key}.')
    if not trips['is_frequency_based'].isin(('', '0', '1')).all():
        raise ValueError('Invalid is_frequency_based value in the trip lookup.')
    stop_ids, trip_ids = set(stations['stop_id']), set(trips['trip_id'])
    counts = Counter(scanned_rows=0, matched_rows=0, chunks_read=0,
                     blank_arrival_times=0, blank_departure_times=0,
                     arrivals_at_or_after_24h=0, departures_at_or_after_24h=0,
                     frequency_template_rows=0)
    by_station = Counter()
    matched_trips, matched_stops, seen_keys = set(), set(), set()
    temporary = []
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as feed:
            members = index_members(feed)
            member = members.get('stop_times.txt')
            if member is None:
                raise ValueError('Missing stop_times.txt in archive.')
            provenance = check_trip_audit(trips_path, members, date_key)
            with feed.open(member) as binary:
                with io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as text:
                    header = next(csv.reader(text), [])
            check_header(header, STOP_TIME_REQUIRED, 'stop_times.txt')
            columns = [field for field in STOP_TIME_REQUIRED + STOP_TIME_OPTIONAL if field in header]
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                    dir=output.parent, prefix=f'.{output.name}.', delete=False) as stream:
                temporary.append(Path(stream.name))
                csv.writer(stream, lineterminator='\n').writerow(OUTPUT_FIELDS)
                with feed.open(member) as binary:
                    with pd.read_csv(binary, encoding='utf-8-sig', dtype=str,
                            na_filter=False, keep_default_na=False, usecols=columns,
                            chunksize=chunksize, on_bad_lines='error') as reader:
                        for chunk in reader:
                            counts['chunks_read'] += 1
                            counts['scanned_rows'] += len(chunk)
                            selected = filter_chunk(chunk, stations, trips, stop_ids, trip_ids, seen_keys)
                            if not selected.empty:
                                selected.to_csv(stream, index=False, header=False, na_rep='', lineterminator='\n')
                                counts['matched_rows'] += len(selected)
                                counts['blank_arrival_times'] += int(selected['arrival_time'].eq('').sum())
                                counts['blank_departure_times'] += int(selected['departure_time'].eq('').sum())
                                counts['arrivals_at_or_after_24h'] += int(selected['arrival_seconds'].ge(86400).sum())
                                counts['departures_at_or_after_24h'] += int(selected['departure_seconds'].ge(86400).sum())
                                counts['frequency_template_rows'] += int(selected['is_frequency_based'].eq('1').sum())
                                by_station.update(selected['target_station'])
                                matched_trips.update(selected['trip_id'])
                                matched_stops.update(selected['stop_id'])
                            print(f'Scanned {counts["scanned_rows"]:,} rows; '
                                  f'matched {counts["matched_rows"]:,}', flush=True)
            summary = {
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'service_date': date_key, 'archive': str(archive),
                'stations_input': str(stations_path), 'trips_input': str(trips_path),
                'chunksize': chunksize, 'input_stop_ids': len(stop_ids),
                'input_trip_ids': len(trip_ids), **dict(counts),
                'matched_trip_ids': len(matched_trips), 'matched_stop_ids': len(matched_stops),
                'rows_by_station': {name: by_station[name] for name in sorted(set(stations['target_station']))},
                'target_stop_ids_without_matches': sorted(stop_ids - matched_stops),
                'trip_input_provenance': provenance,
                'stop_times_member': {'bytes': member.file_size, 'crc32': f'{member.CRC:08x}'},
                'scope': 'Visits to either target station by active rail trips. Original IDs and time strings '
                         'are preserved. Seconds are service-day offsets. No time interpolation, '
                         'frequency expansion, or restriction to trips serving both stations.',
            }
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                prefix=f'.{audit_path.name}.', delete=False) as stream:
            temporary.append(Path(stream.name))
            json.dump(summary, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temporary[0].replace(output)
        temporary[1].replace(audit_path)
    finally:
        for path in temporary:
            if path.exists():
                path.unlink()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE, help='Original GTFS ZIP')
    parser.add_argument('--stations', type=Path, default=DEFAULT_OUTPUT_DIR / 'target_stations.csv',
                        help='Step 2 station CSV')
    parser.add_argument('--trips', type=Path, help='Step 3 CSV; defaults to active_rail_trips_DATE.csv')
    parser.add_argument('--output', type=Path, help='Output CSV; defaults to scheduled_timetable_DATE.csv')
    parser.add_argument('--date', default='20260917', help='GTFS service date: YYYYMMDD or YYYY-MM-DD')
    parser.add_argument('--chunksize', type=int, default=500000, help='Maximum source rows per chunk')
    args = parser.parse_args()
    try:
        target = parse_date(args.date)
        trips = args.trips or DEFAULT_OUTPUT_DIR / f'active_rail_trips_{target:%Y%m%d}.csv'
        output = args.output or DEFAULT_OUTPUT_DIR / f'scheduled_timetable_{target:%Y%m%d}.csv'
        summary = extract_timetable(args.archive, args.stations, trips, output, target, args.chunksize)
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(f'Wrote {summary["matched_rows"]:,} station visits to {output}')
    print(f'Audit summary: {output.with_suffix(".summary.json")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
