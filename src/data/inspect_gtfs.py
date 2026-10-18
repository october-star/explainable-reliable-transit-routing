"""Validate a local GTFS ZIP and report files, sizes, fields, and date coverage.

Uses only the Python standard library; importing this module does not run it.
Large tables are streamed, but reference checks retain ID sets in memory.
Existing extracted files are reused only when their size and CRC match the ZIP.
"""

import argparse
import csv
import hashlib
import json
import re
import zipfile
import zlib
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


EXPECTED = {
    'stops.txt': 'stop_id stop_name stop_lat stop_lon location_type parent_station',
    'routes.txt': 'route_id agency_id route_short_name route_long_name route_type',
    'trips.txt': 'route_id service_id trip_id',
    'stop_times.txt': 'trip_id arrival_time departure_time stop_id stop_sequence',
    'calendar.txt': 'service_id monday tuesday wednesday thursday friday saturday sunday start_date end_date',
    'calendar_dates.txt': 'service_id date exception_type',
    'feed_info.txt': 'feed_publisher_name feed_publisher_url feed_lang feed_start_date feed_end_date feed_version',
}
REQUIRED_VALUES = {
    'agency.txt': 'agency_id agency_name agency_url agency_timezone',
    'stops.txt': 'stop_id',
    'routes.txt': 'route_id route_type',
    'trips.txt': 'route_id service_id trip_id',
    'stop_times.txt': 'trip_id stop_id stop_sequence',
    'calendar.txt': EXPECTED['calendar.txt'],
    'calendar_dates.txt': EXPECTED['calendar_dates.txt'],
    'feed_info.txt': 'feed_publisher_name feed_publisher_url feed_lang',
    'frequencies.txt': 'trip_id start_time end_time headway_secs',
    'transfers.txt': 'from_stop_id to_stop_id transfer_type',
}
PRIMARY_KEYS = {'agency.txt': 'agency_id', 'stops.txt': 'stop_id',
                'routes.txt': 'route_id', 'trips.txt': 'trip_id', 'calendar.txt': 'service_id'}


def write_report(report, out):
    purposes = {
        'agency.txt': 'Transit agencies', 'stops.txt': 'Stops, platforms, and parent stations',
        'routes.txt': 'Route names and transport types', 'trips.txt': 'Trips and service IDs',
        'stop_times.txt': 'Scheduled arrivals, departures, and stop sequences',
        'calendar.txt': 'Regular service dates', 'calendar_dates.txt': 'Service date exceptions',
        'feed_info.txt': 'Feed version and coverage dates', 'transfers.txt': 'Transfer rules',
        'frequencies.txt': 'Frequency-based services',
    }
    f = report['feed_info'][0] if report['feed_info'] else {}
    t = report['target_service']
    lines = [
        '# GTFS Step 1 Inspection Report', '',
        f"Inspected at (UTC): {report['inspected_at_utc']}", '',
        '## Results', '',
        f"- Version: `{f.get('feed_version', 'missing')}`; coverage: `{f.get('feed_start_date', 'missing')}` to `{f.get('feed_end_date', 'missing')}` (inclusive).",
        f"- Covers target date `{report['target_date']}`: **{'yes' if report['feed_covers_target'] else 'no'}**.",
        f"- Active service IDs on the target date: **{t['active_services']:,}**; matching trip records: **{t['active_trip_records']:,}**; matching stop-time records: **{t['active_stop_time_rows']:,}**.",
        '- Target-date counts use calendar date ranges and weekday flags, then apply calendar_dates additions (1) and removals (2). Frequency-based services are not expanded, so trip record counts do not equal actual departure counts.',
        f"- All extracted files match the ZIP member sizes and CRCs. Issue count from the implemented checks: **{sum(report['issues'].values()):,}** (see scope below).", '',
        '## Source and Files', '',
        f"[Official dataset page]({report['source_page']}). This script checks a user-supplied local ZIP without downloading or verifying official checksums. SHA-256 identifies the local file contents.", '',
        f"- Source ZIP: `{report['archive']}`",
        f"- Extraction directory: `{report['extracted_directory']}`",
        f"- SHA-256: `{report['sha256']}`",
        f"- ZIP size: {report['archive_bytes']:,} bytes ({report['archive_bytes']/1024**2:,.2f} MiB).",
        f"- Total extracted size: {report['uncompressed_bytes']:,} bytes ({report['uncompressed_bytes']/1024**3:,.3f} GiB).", '',
        'Row counts exclude headers. Sizes refer to extracted files. All rows are parsed as UTF-8 CSV, with an optional BOM.', '',
        '| File | Purpose | Data rows | Fields | Size (MiB) |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for item in report['files']:
        lines.append(f"| `{item['name']}` | {purposes.get(item['name'], '')} | {item['rows']:,} | {len(item['fields'])} | {item['bytes']/1024**2:,.3f} |")
    lines += ['', '## Field Checks', '',
              'Actual fields and empty-cell counts are listed below. Empty values are not necessarily errors; required and conditionally required rules determine validity. The seven requested files and their expected core columns have been checked.', '']
    for item in report['files']:
        lines += [f"### {item['name']}", '',
                  '- Fields: ' + ', '.join(f'`{field}`' for field in item['fields']) + '.',
                  '- Missing expected fields: ' + (', '.join(item['missing_expected_fields']) or 'none') + '.',
                  '- Duplicate header fields: ' + (', '.join(item['duplicate_header_fields']) or 'none') + '.',
                  '- Empty cells: ' + ('; '.join(f'`{k}` = {v:,}' for k, v in item['empty_cells'].items() if v) or 'none') + '.', '']
    lines += ['## Feed Information and Target-Date Service', '', '| Field | Value |', '| --- | --- |']
    lines += [f'| `{k}` | `{v}` |' for k, v in f.items()]
    lines += ['', '| Target-date statistic | Count |', '| --- | ---: |',
              f"| Services active in the regular calendar | {t['base_active_services']:,} |",
              f"| Addition exception records | {t.get('exception_type_1_rows', 0):,} |",
              f"| Removal exception records | {t.get('exception_type_2_rows', 0):,} |",
              f"| Active service IDs after exceptions | {t['active_services']:,} |",
              f"| Matching trip records | {t['active_trip_records']:,} |",
              f"| Matching stop-time records | {t['active_stop_time_rows']:,} |", '',
              'Calendar date ranges: `' + json.dumps(report['date_ranges'], ensure_ascii=False) + '`.', '',
              '## Integrity and Data Characteristics', '',
              'Checks cover CSV row widths; core required values; primary-key uniqueness for agencies, stops, routes, trips, and calendar services; route-to-agency, trip-to-route/service, stop-time-to-trip/stop, stop-to-parent-station, frequency-to-trip, and transfer-to-stop references; calendar dates and weekday flags; exception dates and types; required stop coordinates; time formats and arrival/departure ordering at each stop; and nonnegative integer stop_sequence values.', '']
    if report['issues']:
        lines += ['| Finding | Count |', '| --- | ---: |']
        lines += [f'| {key} | {value:,} |' for key, value in report['issues'].items()]
    else:
        lines += ['No issues were found by the implemented checks.']
    lines += ['', 'Raw category values and time statistics are shown below. Transport types retain the original provider codes.', '', '```json',
              json.dumps(report['distributions'], ensure_ascii=False, indent=2), '```', '',
              'GTFS permits hours of 24 or more for times after midnight. These records are counted separately, not treated as errors. Empty arrival_time/departure_time values are counted without evaluating their conditional requirements. Date and time interpretation follows the [GTFS reference](https://gtfs.org/documentation/schedule/reference/).', '',
              'Scope limitations: this report is not a complete GTFS compliance certification. Composite-key uniqueness, consecutive-stop chronology, all enum and conditional requirements, and transfer semantics are not checked. Frequencies are not expanded. The local archive has not been verified against the official source online.', '',
              '## Reproduction', '',
              'Run from the project root. All arguments are optional and have project-relative defaults. Existing extracted files are reused after size and CRC checks; mismatching files are not overwritten:', '', '```sh',
              'python3 src/inspect_gtfs.py \\',
              '  --archive data/raw/gtfs/gtfs_fp2026_20260916.zip \\',
              '  --extract-to data/raw/gtfs/gtfs_fp2026_20260916_recheck \\',
              '  --output outputs/gtfs_inspection/20260916_recheck \\',
              '  --date 20260917', '```', '',
              'Detailed machine-readable results are saved alongside this report in `inspection.json`, including per-file sizes, CRC values, field lists, empty-cell counts, and check results.', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


@lru_cache(maxsize=4096)
def valid_date(value):
    try:
        return bool(re.fullmatch(r'[0-9]{8}', value)) and datetime.strptime(value, '%Y%m%d') is not None
    except ValueError:
        return False


@lru_cache(maxsize=262144)
def seconds(value):
    if not re.fullmatch(r'[0-9]{2,}:[0-9]{2}:[0-9]{2}', value):
        return None
    h, m, s = map(int, value.split(':'))
    return h * 3600 + m * 60 + s if m < 60 and s < 60 else None


def inspect(archive, destination, out, target):
    if not valid_date(target):
        raise ValueError('Target date must be a valid YYYYMMDD date')
    if not archive.is_file():
        raise FileNotFoundError(f'Archive not found: {archive}. Specify its path with --archive.')
    out.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    manifest = []
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            if Path(member.filename).name != member.filename:
                raise ValueError(f'Unexpected archive path: {member.filename}')
            path = destination / member.filename
            if path.exists():
                if not path.is_file() or path.stat().st_size != member.file_size:
                    raise ValueError(f'Existing file size differs from ZIP: {path}. Use a new --extract-to directory.')
                print(f'Verifying existing file CRC: {member.filename}', flush=True)
                crc = 0
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        crc = zlib.crc32(block, crc)
                if (crc & 0xffffffff) != member.CRC:
                    raise ValueError(f'Existing file CRC differs from ZIP: {path}. Use a new --extract-to directory.')
            else:
                print(f'Extracting and verifying CRC: {member.filename}', flush=True)
                z.extract(member, destination)
            manifest.append({'name': member.filename, 'bytes': member.file_size,
                             'compressed_bytes': member.compress_size, 'crc32': f'{member.CRC:08x}'})
    tables = {entry['name']: entry for entry in manifest}
    missing_files = sorted(set(EXPECTED) - tables.keys())
    if missing_files:
        raise ValueError(f'Missing requested files: {missing_files}')
    ids = {name: set() for name in PRIMARY_KEYS}
    services = set()
    active_services = set()
    active_trips = set()
    used_stops = set()
    issues = Counter()
    distributions = {}
    feed = []
    date_ranges = {}
    target_stats = Counter(base_active_services=0, active_stop_time_rows=0)
    weekday = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday',
               'saturday', 'sunday')[datetime.strptime(target, '%Y%m%d').weekday()]
    order = ['agency.txt', 'stops.txt', 'routes.txt', 'calendar.txt',
             'calendar_dates.txt', 'trips.txt', 'feed_info.txt', 'frequencies.txt',
             'transfers.txt', 'stop_times.txt']
    order += sorted(tables.keys() - set(order))
    for name in order:
        if name not in tables:
            continue
        print(f'Inspecting: {name}', flush=True)
        info = tables[name]
        blanks = Counter()
        counts = Counter()
        row_count = 0
        with (destination / name).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if not header:
                raise ValueError(f'Empty file or header: {name}')
            pos = {column: i for i, column in enumerate(header)}
            info['fields'] = header
            info['missing_expected_fields'] = sorted(set(EXPECTED.get(name, '').split()) - set(header))
            info['duplicate_header_fields'] = [k for k, v in Counter(header).items() if v > 1]
            if info['missing_expected_fields']:
                raise ValueError(f'Missing fields in {name}: {info["missing_expected_fields"]}')
            def get(column):
                return row[pos[column]] if column in pos else ''
            for row in reader:
                row_count += 1
                if len(row) != len(header):
                    issues[f'{name}: wrong column count'] += 1
                    continue
                blanks.update(i for i, value in enumerate(row) if value == '')
                if name in PRIMARY_KEYS:
                    key = get(PRIMARY_KEYS[name])
                    if key in ids[name]:
                        issues[f'{name}: duplicate primary key'] += 1
                    ids[name].add(key)
                if name == 'stops.txt':
                    kind = get('location_type') or '0'
                    counts[kind] += 1
                    if kind in ('0', '1', '2'):
                        if not get('stop_name'):
                            issues['stops.txt: missing conditional stop_name'] += 1
                        try:
                            lat, lon = float(get('stop_lat')), float(get('stop_lon'))
                            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                                raise ValueError()
                        except ValueError:
                            issues['stops.txt: invalid required coordinates'] += 1
                elif name == 'routes.txt':
                    counts[get('route_type')] += 1
                    if get('agency_id') not in ids['agency.txt']:
                        issues['routes.txt: unknown agency_id'] += 1
                    if not get('route_short_name') and not get('route_long_name'):
                        issues['routes.txt: both names empty'] += 1
                elif name == 'calendar.txt':
                    sid = get('service_id')
                    services.add(sid)
                    start, end = get('start_date'), get('end_date')
                    if not valid_date(start) or not valid_date(end) or start > end:
                        issues['calendar.txt: invalid date interval'] += 1
                    for day in 'monday tuesday wednesday thursday friday saturday sunday'.split():
                        if get(day) not in ('0', '1'):
                            issues['calendar.txt: invalid weekday flag'] += 1
                    if start <= target <= end and get(weekday) == '1':
                        active_services.add(sid)
                        target_stats['base_active_services'] += 1
                    date_ranges['calendar_start_min'] = min(date_ranges.get('calendar_start_min', start), start)
                    date_ranges['calendar_end_max'] = max(date_ranges.get('calendar_end_max', end), end)
                elif name == 'calendar_dates.txt':
                    sid, date, kind = get('service_id'), get('date'), get('exception_type')
                    services.add(sid)
                    counts[kind] += 1
                    if not valid_date(date):
                        issues['calendar_dates.txt: invalid date'] += 1
                    if kind not in ('1', '2'):
                        issues['calendar_dates.txt: invalid exception_type'] += 1
                    date_ranges['exception_date_min'] = min(date_ranges.get('exception_date_min', date), date)
                    date_ranges['exception_date_max'] = max(date_ranges.get('exception_date_max', date), date)
                    if date == target:
                        target_stats[f'exception_type_{kind}_rows'] += 1
                        if kind == '1':
                            active_services.add(sid)
                        elif kind == '2':
                            active_services.discard(sid)
                elif name == 'trips.txt':
                    if get('route_id') not in ids['routes.txt']:
                        issues['trips.txt: unknown route_id'] += 1
                    if get('service_id') not in services:
                        issues['trips.txt: unknown service_id'] += 1
                    if get('service_id') in active_services:
                        active_trips.add(get('trip_id'))
                elif name == 'feed_info.txt':
                    feed.append(dict(zip(header, row)))
                elif name in ('frequencies.txt', 'stop_times.txt'):
                    tid = get('trip_id')
                    if tid not in ids['trips.txt']:
                        issues[f'{name}: unknown trip_id'] += 1
                    if name == 'frequencies.txt':
                        continue
                    stop = get('stop_id')
                    used_stops.add(stop)
                    if stop not in ids['stops.txt']:
                        issues['stop_times.txt: unknown stop_id'] += 1
                    if tid in active_trips:
                        target_stats['active_stop_time_rows'] += 1
                    seq = get('stop_sequence')
                    if not re.fullmatch(r'[0-9]+', seq):
                        issues['stop_times.txt: invalid stop_sequence'] += 1
                    arrival, departure = get('arrival_time'), get('departure_time')
                    a, d = seconds(arrival), seconds(departure)
                    for field, value, parsed in [('arrival_time', arrival, a), ('departure_time', departure, d)]:
                        if value and parsed is None:
                            issues[f'stop_times.txt: invalid {field}'] += 1
                        if parsed is not None:
                            counts[f'{field}_over_24h'] += int(parsed >= 86400)
                            counts[f'{field}_max_seconds'] = max(counts[f'{field}_max_seconds'], parsed)
                    if a is not None and d is not None and a > d:
                        issues['stop_times.txt: arrival after departure'] += 1
                    if row_count % 5000000 == 0:
                        print(f'  {row_count:,} stop_time rows checked', flush=True)
                elif name == 'transfers.txt':
                    for field in ('from_stop_id', 'to_stop_id'):
                        if get(field) not in ids['stops.txt']:
                            issues[f'transfers.txt: unknown {field}'] += 1
        info['rows'] = row_count
        info['empty_cells'] = {column: blanks[i] for i, column in enumerate(header)}
        for column in REQUIRED_VALUES.get(name, '').split():
            if column not in pos:
                issues[f'{name}: missing core field {column}'] += 1
            elif blanks[pos[column]]:
                issues[f'{name}: blank required {column}'] += blanks[pos[column]]
        if counts:
            distributions[name] = dict(counts)
        print(f'  {row_count:,} rows; {len(header)} fields', flush=True)
    # Parent references may point forward, so validate after all stops have been read.
    with (destination / 'stops.txt').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('parent_station') and row['parent_station'] not in ids['stops.txt']:
                issues['stops.txt: unknown parent_station'] += 1
    target_stats['active_services'] = len(active_services)
    target_stats['active_trip_records'] = len(active_trips)
    if len(feed) != 1:
        issues['feed_info.txt: expected exactly one data row'] += 1
    report = {
        'inspected_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_page': 'https://data.opentransportdata.swiss/en/dataset/timetable-2026-gtfs2020',
        'provenance': 'User-supplied local archive; this script does not download or compare against an official checksum.',
        'archive': str(archive.resolve()), 'sha256': digest.hexdigest(),
        'archive_bytes': archive.stat().st_size, 'uncompressed_bytes': sum(i['bytes'] for i in manifest),
        'extracted_directory': str(destination.resolve()),
        'zip_crc_check': 'extracted file sizes and CRCs match ZIP metadata; reused members were not decompressed again',
        'target_date': target, 'feed_info': feed,
        'feed_covers_target': bool(feed) and all(valid_date(f.get('feed_start_date', '')) and valid_date(f.get('feed_end_date', '')) and f['feed_start_date'] <= target <= f['feed_end_date'] for f in feed),
        'date_ranges': date_ranges, 'target_service': dict(target_stats),
        'files': manifest, 'distributions': distributions, 'unique_stops_in_stop_times': len(used_stops),
        'issues': dict(issues),
        'scope': 'Full CSV scan, requested column presence, empty cells, core key uniqueness, core references, calendar dates and selected time/coordinate checks. Not a complete GTFS compliance validator; composite key uniqueness, consecutive-stop chronology, transfer semantics and frequency expansion are not checked.',
    }
    (out / 'inspection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(report, out)
    print(json.dumps({k: report[k] for k in ('sha256', 'archive_bytes', 'uncompressed_bytes', 'feed_info', 'feed_covers_target', 'target_service', 'distributions', 'issues')}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--archive', type=Path,
                        default=project_root / 'data/raw/gtfs/gtfs_fp2026_20260916.zip',
                        help='Local GTFS ZIP archive')
    parser.add_argument('--extract-to', type=Path,
                        help='Extraction directory; defaults to the archive path without its suffix')
    parser.add_argument('--output', type=Path,
                        default=project_root / 'outputs/gtfs_inspection/20260916',
                        help='Directory for inspection.json and report.md')
    parser.add_argument('--date', default='20260917', help='Target service date in YYYYMMDD format')
    args = parser.parse_args()
    if args.extract_to is None:
        args.extract_to = args.archive.with_suffix('')
    inspect(args.archive, args.extract_to, args.output, args.date)
