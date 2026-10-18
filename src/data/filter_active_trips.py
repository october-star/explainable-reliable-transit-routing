"""Select scheduled rail trips for a GTFS service date from a local ZIP.

Run from the project root:
    python3 src/data/filter_active_trips.py
    python3 src/data/filter_active_trips.py --date 2026-09-17
    python3 src/data/filter_active_trips.py --route-types 102 103 106 109

Active services = (regular calendar services | additions) - removals.
The default rail policy includes standard type 2 and extended types 100-117,
including special, tourist, and vehicle-transport rail categories. It excludes
bus, metro, tram, and funicular categories. Filtering uses route_type, not names.
This step covers the entire feed; it does not restrict trips to target stations.
The date is a GTFS service date, not a midnight-to-midnight time window.
Frequency-based trip IDs are retained and flagged, but not expanded into runs.
Static schedules do not establish that a service actually operated.

Outputs: a CSV with one row per selected trip_id and a JSON audit summary.
Only the Python standard library is required. No work is done on import.

References:
https://opentransportdata.swiss/de/cookbook/timetable-cookbook/gtfs/
https://developers.google.com/transit/gtfs/reference/extended-route-types
https://gtfs.org/documentation/schedule/reference/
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = PROJECT_ROOT / 'data/raw/gtfs/GTFS_FP2026_20260916.zip'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data/processed/gtfs'
RAIL_ROUTE_TYPES = frozenset({2} | set(range(100, 118)))
WEEKDAYS = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')
OUTPUT_FIELDS = (
    'trip_id', 'service_id', 'route_id', 'route_type', 'route_desc',
    'route_short_name', 'route_long_name', 'agency_id', 'trip_short_name',
    'trip_headsign', 'direction_id', 'original_trip_id', 'service_date',
    'is_frequency_based',
)


def parse_date(value):
    if re.fullmatch(r'[0-9]{8}', value):
        return datetime.strptime(value, '%Y%m%d').date()
    if re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', value):
        return datetime.strptime(value, '%Y-%m-%d').date()
    raise ValueError(f'Invalid date {value!r}; expected YYYYMMDD or YYYY-MM-DD.')


def resolve_archive(path):
    path = Path(path).expanduser()
    if path.is_file():
        return path.resolve()
    candidates = ([p for p in path.parent.iterdir()
                   if p.is_file() and p.name.casefold() == path.name.casefold()]
                  if path.parent.is_dir() else [])
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise ValueError(f'Archive missing or filename ambiguous: {path}. Specify --archive.')


def index_members(feed):
    members = {}
    for member in feed.infolist():
        if member.is_dir():
            continue
        name = Path(member.filename).name.casefold()
        if name in members:
            raise ValueError(f'Duplicate ZIP table name: {name}')
        members[name] = member
    return members


def read_table(feed, members, name, required):
    """Stream validated CSV rows without extracting the archive."""
    if name not in members:
        raise ValueError(f'Missing required table: {name}')
    with feed.open(members[name]) as binary:
        with io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                raise ValueError(f'Duplicate column names in {name}.')
            missing = set(required) - set(fields)
            if missing:
                raise ValueError(f'Missing columns in {name}: {sorted(missing)}')
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f'Wrong column count in {name} near line {reader.line_num}.')
                if any(not row[field].strip() for field in required):
                    raise ValueError(f'Empty required value in {name} near line {reader.line_num}.')
                yield row


def select_services(feed, members, target):
    """Apply date exceptions after the weekly calendar, independent of row order."""
    date_key = target.strftime('%Y%m%d')
    weekday = WEEKDAYS[target.weekday()]
    base, calendar_ids = set(), set()
    stats = Counter(calendar_rows=0, calendar_dates_rows=0)
    if 'calendar.txt' not in members and 'calendar_dates.txt' not in members:
        raise ValueError('At least one of calendar.txt and calendar_dates.txt is required.')
    if 'calendar.txt' in members:
        required = ('service_id', 'start_date', 'end_date') + WEEKDAYS
        date_cache = {}
        for row in read_table(feed, members, 'calendar.txt', required):
            stats['calendar_rows'] += 1
            sid = row['service_id']
            if sid in calendar_ids:
                raise ValueError(f'Duplicate service_id in calendar.txt: {sid}')
            calendar_ids.add(sid)
            for field in ('start_date', 'end_date'):
                value = row[field]
                if value not in date_cache:
                    if not re.fullmatch(r'[0-9]{8}', value):
                        raise ValueError(f'Invalid GTFS date: {value!r}')
                    date_cache[value] = parse_date(value)
            start, end = date_cache[row['start_date']], date_cache[row['end_date']]
            if start > end or any(row[day] not in ('0', '1') for day in WEEKDAYS):
                raise ValueError(f'Invalid calendar interval or weekday flag for {sid}.')
            if start <= target <= end and row[weekday] == '1':
                base.add(sid)

    exceptions = {}
    if 'calendar_dates.txt' in members:
        for row in read_table(feed, members, 'calendar_dates.txt',
                              ('service_id', 'date', 'exception_type')):
            stats['calendar_dates_rows'] += 1
            if row['date'] != date_key:
                continue
            sid, kind = row['service_id'], row['exception_type']
            if kind not in ('1', '2'):
                raise ValueError(f'Invalid target-date exception_type for {sid}: {kind}')
            if sid in exceptions:
                raise ValueError(f'Duplicate or conflicting exception for {sid} on {date_key}.')
            exceptions[sid] = kind
    additions = {sid for sid, kind in exceptions.items() if kind == '1'}
    removals = {sid for sid, kind in exceptions.items() if kind == '2'}
    active = (base | additions) - removals
    stats.update({
        'base_active_services': len(base), 'addition_records': len(additions),
        'removal_records': len(removals), 'new_services_added': len(additions - base),
        'base_services_removed': len(removals & base), 'active_services': len(active),
    })
    return active, {'weekday': weekday, **dict(stats)}


def read_feed_info(feed, members, target):
    if 'feed_info.txt' not in members:
        return {'coverage_verified': False}
    rows = list(read_table(feed, members, 'feed_info.txt', ()))
    if len(rows) != 1:
        raise ValueError('feed_info.txt must contain exactly one row.')
    info = rows[0]
    start, end = info.get('feed_start_date', ''), info.get('feed_end_date', '')
    info['coverage_verified'] = False
    if start and end:
        if not parse_date(start) <= target <= parse_date(end):
            raise ValueError(f'Target date lies outside feed coverage: {start} to {end}.')
        info['coverage_verified'] = True
    return info


def select_trips(feed, members, active, target, route_types):
    routes = {}
    for row in read_table(feed, members, 'routes.txt', ('route_id', 'route_type')):
        rid = row['route_id']
        if rid in routes:
            raise ValueError(f'Duplicate route_id: {rid}')
        if not re.fullmatch(r'[0-9]+', row['route_type']):
            raise ValueError(f'Invalid route_type for {rid}: {row["route_type"]!r}')
        routes[rid] = row
    frequency_ids = set()
    if 'frequencies.txt' in members:
        frequency_ids = {row['trip_id'] for row in read_table(
            feed, members, 'frequencies.txt', ('trip_id',))}

    rows, seen = [], set()
    counts = Counter(total_trip_records=0, active_trip_records=0,
                     active_excluded_route_type_trip_records=0, active_rail_trip_records=0,
                     frequency_based_rail_trip_records=0)
    by_type = Counter()
    for trip in read_table(feed, members, 'trips.txt', ('trip_id', 'service_id', 'route_id')):
        counts['total_trip_records'] += 1
        tid = trip['trip_id']
        if tid in seen:
            raise ValueError(f'Duplicate trip_id: {tid}')
        seen.add(tid)
        if trip['service_id'] not in active:
            continue
        counts['active_trip_records'] += 1
        rid = trip['route_id']
        if rid not in routes:
            raise ValueError(f'Active trip {tid} references unknown route_id: {rid}')
        route = routes[rid]
        if int(route['route_type']) not in route_types:
            counts['active_excluded_route_type_trip_records'] += 1
            continue
        selected = {field: trip.get(field, '') for field in OUTPUT_FIELDS}
        for field in ('route_type', 'route_desc', 'route_short_name', 'route_long_name', 'agency_id'):
            selected[field] = route.get(field, '')
        selected['service_date'] = target.strftime('%Y%m%d')
        selected['is_frequency_based'] = '1' if tid in frequency_ids else '0'
        rows.append(selected)
        counts['active_rail_trip_records'] += 1
        counts['frequency_based_rail_trip_records'] += int(tid in frequency_ids)
        by_type[route['route_type']] += 1
    rows.sort(key=lambda row: row['trip_id'])
    return rows, {**dict(counts), 'rail_trip_counts_by_route_type': dict(sorted(by_type.items()))}


def write_outputs(rows, summary, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    audit = output.with_suffix('.summary.json')
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                dir=output.parent, prefix=f'.{output.name}.', delete=False) as stream:
            temporary.append(Path(stream.name))
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                dir=output.parent, prefix=f'.{audit.name}.', delete=False) as stream:
            temporary.append(Path(stream.name))
            json.dump(summary, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temporary[0].replace(output)
        temporary[1].replace(audit)
    finally:
        for path in temporary:
            if path.exists():
                path.unlink()
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE, help='Local GTFS ZIP')
    parser.add_argument('--date', default='20260917', help='Service date: YYYYMMDD or YYYY-MM-DD')
    parser.add_argument('--output', type=Path,
                        help='CSV destination; defaults to data/processed/gtfs/active_rail_trips_DATE.csv')
    parser.add_argument('--route-types', nargs='+', type=int, default=sorted(RAIL_ROUTE_TYPES),
                        help='Rail route_type allowlist')
    args = parser.parse_args()
    try:
        target = parse_date(args.date)
        route_types = set(args.route_types)
        if not route_types <= RAIL_ROUTE_TYPES:
            raise ValueError('--route-types must contain only 2 or extended rail types 100-117.')
        archive = resolve_archive(args.archive)
        output = (args.output or DEFAULT_OUTPUT_DIR / f'active_rail_trips_{target:%Y%m%d}.csv').expanduser().resolve()
        if output.suffix.lower() != '.csv':
            raise ValueError('--output must have a .csv extension.')
        if archive in (output, output.with_suffix('.summary.json')):
            raise ValueError('Outputs must not overwrite the input archive.')
        with zipfile.ZipFile(archive) as feed:
            members = index_members(feed)
            feed_info = read_feed_info(feed, members, target)
            print(f'Computing active services for {target.isoformat()}...', flush=True)
            active, service_stats = select_services(feed, members, target)
            print(f'Active services: {len(active):,}. Filtering trips by route_type...', flush=True)
            rows, trip_stats = select_trips(feed, members, active, target, route_types)
            summary = {
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'archive': str(archive), 'archive_bytes': archive.stat().st_size,
                'service_date': target.strftime('%Y%m%d'), 'feed_info': feed_info,
                'allowed_route_types': sorted(route_types), 'service_selection': service_stats,
                'trip_selection': trip_stats, 'active_service_ids': sorted(active),
                'input_tables': {name: {'bytes': member.file_size, 'crc32': f'{member.CRC:08x}'}
                                 for name, member in members.items() if name in (
                                     'calendar.txt', 'calendar_dates.txt', 'routes.txt',
                                     'trips.txt', 'feed_info.txt', 'frequencies.txt')},
                'scope': 'Scheduled service-date rail trip IDs across the feed, not observed operations. '
                         'No station filter or frequency expansion. Exception validation is limited to the target date.',
            }
        audit = write_outputs(rows, summary, output)
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(f'Active rail trip IDs: {len(rows):,}')
    print(f'CSV: {output}')
    print(f'Audit summary: {audit}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
