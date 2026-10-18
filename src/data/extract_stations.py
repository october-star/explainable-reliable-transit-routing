"""Identify target stations and their descendants in a local GTFS ZIP.

Run from the project root with no arguments:
    python3 src/data/extract_stations.py

Only stops.txt is read; the ZIP is not extracted. Names are matched exactly
after Unicode, whitespace, and case normalization. Parent relationships,
not stop-ID prefixes or platform labels, determine station membership.
All source values are preserved. Blank location_type means type 0 only in
the derived effective_location_type column. No transport-mode filter is
applied: join stop_times, trips, and routes in a later step to identify rail.

Uses only the Python standard library. Importing this module does not run it.
"""

import argparse
import csv
import io
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = PROJECT_ROOT / 'data/raw/gtfs/GTFS_FP2026_20260916.zip'
DEFAULT_OUTPUT = PROJECT_ROOT / 'data/processed/gtfs/target_stations.csv'
TARGET_STATIONS = ('Z\u00fcrich HB', 'Bern')
REQUIRED_FIELDS = ('stop_id', 'stop_name', 'parent_station')
SOURCE_FIELDS = (
    'stop_id', 'stop_name', 'location_type', 'parent_station', 'platform_code',
    'stop_lat', 'stop_lon', 'original_stop_id', 'didok',
)
DERIVED_FIELDS = (
    'target_station', 'station_stop_id', 'effective_location_type',
    'is_boarding_stop', 'hierarchy_depth',
)


def normalize_name(value):
    """Retain accents and punctuation while normalizing harmless differences."""
    return ' '.join(unicodedata.normalize('NFC', value).split()).casefold()


def resolve_archive(path):
    """Accept an exact filename or a unique case-insensitive filename match."""
    path = Path(path).expanduser()
    if path.is_file():
        return path.resolve()
    if path.parent.is_dir():
        matches = [candidate for candidate in path.parent.iterdir()
                   if candidate.is_file() and candidate.name.casefold() == path.name.casefold()]
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            raise ValueError(f'Ambiguous archive filename: {path}. Specify the exact path.')
    raise FileNotFoundError(f'Archive not found: {path}. Specify its path with --archive.')


def read_stops(archive):
    """Read the complete stops table and reject malformed or duplicate IDs."""
    stops = {}
    with zipfile.ZipFile(archive) as feed:
        members = [member for member in feed.infolist()
                   if not member.is_dir()
                   and Path(member.filename).name.casefold() == 'stops.txt']
        if len(members) != 1:
            raise ValueError(f'Expected exactly one stops.txt in ZIP; found {len(members)}.')
        with feed.open(members[0]) as binary:
            with io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream, strict=True)
                fields = reader.fieldnames or []
                if len(fields) != len(set(fields)):
                    raise ValueError('stops.txt contains duplicate column names.')
                missing = set(REQUIRED_FIELDS) - set(fields)
                if missing:
                    raise ValueError(f'Missing required columns: {", ".join(sorted(missing))}')
                conflicts = set(DERIVED_FIELDS) & set(fields)
                if conflicts:
                    raise ValueError(f'Source columns conflict with derived fields: {sorted(conflicts)}')
                for row in reader:
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError(f'Wrong column count near CSV line {reader.line_num}.')
                    stop_id = row['stop_id']
                    if not stop_id.strip():
                        raise ValueError(f'Empty stop_id near CSV line {reader.line_num}.')
                    if stop_id in stops:
                        raise ValueError(f'Duplicate stop_id: {stop_id}')
                    stops[stop_id] = row
    if not stops:
        raise ValueError('stops.txt contains no data rows.')
    return stops, fields


def station_root(stop_id, stops):
    """Follow the parent chain to a station, rejecting broken relationships."""
    visited = set()
    current = stop_id
    while True:
        if current in visited:
            raise ValueError(f'Parent cycle encountered while resolving {stop_id}: {current}')
        visited.add(current)
        if current not in stops:
            raise ValueError(f'Missing parent {current} while resolving {stop_id}.')
        row = stops[current]
        parent = row['parent_station']
        kind = row.get('location_type', '').strip() or '0'
        if kind == '1':
            if parent:
                raise ValueError(f'Station {current} unexpectedly has a parent: {parent}')
            return current
        if not parent:
            raise ValueError(f'Matched stop {stop_id} has no station ancestor (type 1).')
        current = parent


def identify_stations(stops):
    """Resolve each target to one station and collect its complete hierarchy."""
    children = defaultdict(list)
    for stop_id, row in stops.items():
        if row['parent_station']:
            children[row['parent_station']].append(stop_id)

    selected = []
    owners = {}
    for target in TARGET_STATIONS:
        matches = [stop_id for stop_id, row in stops.items()
                   if normalize_name(row['stop_name']) == normalize_name(target)]
        if not matches:
            raise ValueError(f'No exact station-name match for {target!r}.')
        roots = {station_root(stop_id, stops) for stop_id in matches}
        if len(roots) != 1:
            raise ValueError(f'Ambiguous station {target!r}: multiple parent stations {sorted(roots)}')
        root = next(iter(roots))
        queue = deque([(root, 0)])
        visited = set()
        while queue:
            stop_id, depth = queue.popleft()
            if stop_id in visited:
                raise ValueError(f'Cycle in station hierarchy for {target!r}: {stop_id}')
            visited.add(stop_id)
            if stop_id in owners:
                raise ValueError(f'Stop {stop_id} belongs to both {owners[stop_id]!r} and {target!r}.')
            owners[stop_id] = target
            row = dict(stops[stop_id])
            kind = row.get('location_type', '').strip() or '0'
            if kind not in ('0', '1', '2', '3', '4'):
                raise ValueError(f'Invalid location_type for selected stop {stop_id}: {kind!r}')
            row.update({
                'target_station': target,
                'station_stop_id': root,
                'effective_location_type': kind,
                # Type 0 is a stop/platform, even without a platform label.
                # This flag makes no claim about the transport mode.
                'is_boarding_stop': '1' if kind == '0' else '0',
                'hierarchy_depth': str(depth),
            })
            selected.append(row)
            queue.extend((child, depth + 1) for child in sorted(children[stop_id]))
        if not any((stops[sid].get('location_type', '').strip() or '0') == '0'
                   for sid in visited):
            raise ValueError(f'No stop/platform records found for {target!r}.')
    return selected


def write_stations(rows, source_fields, output):
    """Write a deterministic UTF-8 CSV, replacing the output only on success."""
    fields = list(SOURCE_FIELDS)
    fields.extend(field for field in source_fields if field not in fields)
    fields.extend(DERIVED_FIELDS)
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', newline='', dir=output.parent,
                prefix=f'.{output.name}.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return output.resolve()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE,
                        help='Local GTFS ZIP; filename matching allows case differences')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Destination CSV; replaced after successful identification')
    args = parser.parse_args()
    try:
        archive = resolve_archive(args.archive)
        if args.output.expanduser().resolve() == archive:
            raise ValueError('Output must not overwrite the input archive.')
        stops, fields = read_stops(archive)
        rows = identify_stations(stops)
        output = write_stations(rows, fields, args.output)
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))

    print(f'Archive: {archive}')
    print(f'Source stop records: {len(stops):,}')
    for target in TARGET_STATIONS:
        group = [row for row in rows if row['target_station'] == target]
        counts = Counter(row['effective_location_type'] for row in group)
        print(f'{target}: station={group[0]["station_stop_id"]}; '
              f'records={len(group)}; stops/platforms={counts["0"]}; '
              f'other descendants={sum(counts[k] for k in ("2", "3", "4"))}')
    print('Transport-mode filtering has not been applied.')
    print(f'Wrote {len(rows)} records to {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
