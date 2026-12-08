"""Replay the complete October–November 2026 Biel/Bienne–Luzern window."""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from src.evaluation.build_historical_transfer_sample import (  # noqa: E402
    GTFS, match_day, schedule_day, station_context, write_transfers,
)


WINDOW_CONFIG = ROOT / 'experiments/configs/historical_transfer_window_20261012_20261122.json'
SCREENING_CONFIG = ROOT / 'experiments/configs/od_screening_v1.json'
DEFAULT_OUTPUT = ROOT / 'data/processed/historical_transfers_20261012_20261122.parquet'


def group_dates(plan):
    start, end = date.fromisoformat(plan['start']), date.fromisoformat(plan['end'])
    releases = sorted((datetime.fromisoformat(published), version)
                      for version, published, _ in plan['gtfs_publications'])
    grouped = defaultdict(list)
    for offset in range((end - start).days + 1):
        operating_day = start + timedelta(days=offset)
        version = next(version for published, version in reversed(releases) if published.date() < operating_day)
        grouped[version].append(operating_day)
    return grouped


def archive_inputs(days, plan, archive_root):
    archives = {month: archive_root / Path(url).name for month, url in plan['ist_archives'].items()}
    members = {}
    for month, path in archives.items():
        with ZipFile(path) as archive:
            for name in archive.namelist():
                member = Path(name).name.lower()
                if member.endswith('_istdaten.csv') and member.startswith(month):
                    if member in members:
                        raise ValueError(f'Duplicate IST daily file: {member} in {path}')
                    members[member] = path, name
    return {day: members[f'{day:%Y-%m-%d}_istdaten.csv'] for day in days}


def schedule_feed(version, gtfs_root, days, config, origin_names=("Biel/Bienne",), destination_name="Luzern"):
    with TemporaryDirectory(prefix=f'transit-{version}-') as directory:
        work = Path(directory)
        feed = gtfs_root / f'gtfs_fp2026_{version}'
        if not feed.is_dir():
            with ZipFile(feed.with_suffix('.zip')) as archive:
                archive.extractall(work / feed.name)
            feed = work / feed.name
        cache = {} if len(days) > 1 else None
        stations = station_context(feed, origin_names, destination_name)
        schedules = {day: schedule_day(day.strftime('%Y%m%d'), feed, config, cache, stations) for day in days}
        if {item[1] for item in schedules.values()} != {version}:
            raise ValueError(f'Feed version does not match publication plan: {version}')
        return schedules


def match_archive_day(day, archive_input, schedule):
    archive_path, member = archive_input
    with TemporaryDirectory(prefix=f'transit-ist-{day}-') as directory:
        daily = Path(directory) / f'{day:%Y-%m-%d}_istdaten.csv'
        with ZipFile(archive_path) as archive, archive.open(member) as source, daily.open('wb') as target:
            copyfileobj(source, target, length=1024 * 1024)
        return match_day(day.strftime('%Y%m%d'), daily, schedule)


def schedule_window(pool, grouped, gtfs_root, config):
    results = [pool.submit(schedule_feed, version, gtfs_root, days, config) for version, days in grouped.items()]
    return {day: schedule for result in results for day, schedule in result.result().items()}


def match_window(pool, inputs, schedules, output):
    results = [pool.submit(match_archive_day, day, inputs[day], schedules[day]) for day in sorted(schedules)]
    rows = [row for result in results for row in result.result()]
    if {row['service_date'] for row in rows} != {day.strftime('%Y%m%d') for day in inputs}:
        raise ValueError('The replay did not produce all requested operating dates')
    write_transfers(rows, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gtfs-root', type=Path, default=GTFS, help='Directory containing GTFS ZIPs or extracted feeds')
    parser.add_argument('--archive-root', type=Path, default=GTFS / 'window_20261012_20261122',
                        help='Directory containing the two official monthly IST ZIPs')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Parquet destination')
    parser.add_argument('--workers', type=int, default=4, help='Maximum GTFS editions replayed in parallel')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    plan = json.loads(WINDOW_CONFIG.read_text(encoding='utf-8'))
    config = json.loads(SCREENING_CONFIG.read_text(encoding='utf-8'))
    grouped = group_dates(plan)
    days = {day for group in grouped.values() for day in group}
    inputs = archive_inputs(days, plan, args.archive_root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        schedules = schedule_window(pool, grouped, args.gtfs_root, config)
        match_window(pool, inputs, schedules, args.output)


if __name__ == '__main__':
    main()
