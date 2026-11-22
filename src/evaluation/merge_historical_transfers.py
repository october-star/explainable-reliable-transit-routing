"""Merge September screening runs into one auditable transfer dataset."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCREENING = ROOT / 'data/intermediate/od_screening'
DEFAULT_OUTPUT = ROOT / 'data/datasets/historical_transfers/historical_transfers_20260901_20260930.csv'


def read_rows(directory, name):
    with (directory / name).open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def event_key(row):
    return row['trip_id'], int(row['stop_sequence']), row['event_type']


def transfer_rows(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError(f'Incomplete screening run: {directory}')
    date = manifest['config']['service_date']
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    feed_version = summary['feed_info']['feed_version']
    visits = {(row['trip_id'], int(row['stop_sequence'])): row
              for row in read_rows(directory, 'matched_visits.csv')}
    events = {event_key(row): row for row in read_rows(directory, 'event_coverage.csv')}
    coverage = {row['candidate_id']: ast.literal_eval(row['transfer_pair_status_counts'])
                for row in read_rows(directory, 'candidate_coverage.csv')}
    pairs = {}
    for candidate in read_rows(directory, 'scheduled_candidates.csv'):
        if (candidate['origin'] != 'Biel/Bienne' or candidate['destination'] != 'Luzern'
                or candidate['via'] not in {'Bern', 'Olten'}):
            continue
        _, incoming, outgoing, _ = map(tuple, json.loads(candidate['required_event_keys']))
        arrival, departure = visits[incoming[:2]], visits[outgoing[:2]]
        if (incoming[2] != 'arrival' or outgoing[2] != 'departure'
                or arrival['stop_id'] != candidate['from_stop_id']
                or departure['stop_id'] != candidate['to_stop_id']):
            raise ValueError(f'Unexpected transfer events: {candidate["candidate_id"]}')
        arrival_event, departure_event = events[incoming], events[outgoing]
        arrival_real = arrival_event['usable_REAL'] == 'True'
        departure_real = departure_event['usable_REAL'] == 'True'
        statuses = coverage[candidate['candidate_id']]
        if sum(statuses.values()) != 1:
            raise ValueError(f'Expected exactly one transfer label: {candidate["candidate_id"]}')
        label = next(iter(statuses))
        minimum = int(candidate['min_transfer_seconds'])
        slack = ''
        if label == 'usable_REAL_pair':
            if not (arrival_real and departure_real):
                raise ValueError(f'Missing usable REAL event: {candidate["candidate_id"]}')
            slack = int(departure['departure_real_seconds']) - int(arrival['arrival_real_seconds']) - minimum
            label = 'insufficient_time' if slack < 0 else 'feasible'
        hour = int(candidate['transfer_departure'].split(':')[0]) // 4 * 4
        key = incoming, outgoing, minimum
        transfer_id = hashlib.sha256(json.dumps([date, *key]).encode()).hexdigest()
        exclusions = []
        if label not in {'feasible', 'insufficient_time'}:
            for side, event in (('arrival', arrival_event), ('departure', departure_event)):
                if event['usable_REAL'] == 'True':
                    continue
                if event['known_cancelled'] == 'True':
                    reason = 'cancelled'
                elif event['known_not_stopping'] == 'True':
                    reason = 'not_stopping'
                elif event['match_status'] != 'exact':
                    reason = event['match_status']
                else:
                    reason = event['raw_status'] or 'missing_time_status'
                    if reason == 'REAL':
                        reason = 'missing_or_invalid_real_time'
                exclusions.append(f'{side}:{reason}')
        row = dict(
            service_date=date, station=candidate['via'],
            incoming_trip_id=incoming[0], incoming_stop_sequence=incoming[1],
            outgoing_trip_id=outgoing[0], outgoing_stop_sequence=outgoing[1],
            planned_arrival=candidate['transfer_arrival'], planned_departure=candidate['transfer_departure'],
            actual_arrival=arrival['ist_AN_PROGNOSE'] if arrival_real else '',
            actual_departure=departure['ist_AB_PROGNOSE'] if departure_real else '',
            arrival_match_status=arrival_event['match_status'],
            departure_match_status=departure_event['match_status'],
            arrival_ist_source_line=arrival_event['source_line'],
            departure_ist_source_line=departure_event['source_line'],
            min_transfer_seconds=minimum, planned_slack_seconds=candidate['planned_slack_seconds'],
            realized_slack_seconds=slack, label=label,
            transfer_departure_period=f'{hour:02d}:00–{hour + 4:02d}:00',
            transfer_id=transfer_id,
            mct_source='GTFS transfers.txt',
            gtfs_feed_version=feed_version,
            mct_rule_type=2,
            mct_rule_source_line=candidate['transfer_rule_source_line'],
            arrival_time_status=arrival_event['raw_status'],
            departure_time_status=departure_event['raw_status'],
            arrival_cancelled=arrival_event['known_cancelled'] == 'True',
            departure_cancelled=departure_event['known_cancelled'] == 'True',
            exclusion_reason=';'.join(exclusions),
        )
        if pairs.setdefault(key, row) != row:
            raise ValueError(f'Conflicting duplicate transfer on {date}: {key}')
    return date, pairs.values()


def september_runs():
    for day in range(1, 31):
        date = f'202609{day:02d}'
        if day == 16:
            yield SCREENING / 'september_2026' / date
        elif day == 17:
            yield SCREENING / '20260917_reproduction'
        elif 18 <= day <= 22:
            yield SCREENING / 'september_2026_cached' / date
        else:
            yield SCREENING / 'september_2026_month' / date


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='*', help='Daily run directories; defaults to September 2026')
    parser.add_argument('--output', type=Path, help='New CSV destination (required for custom runs)')
    args = parser.parse_args()
    if args.runs and not args.output:
        parser.error('--output is required for custom runs')
    rows, dates = [], set()
    for directory in args.runs or september_runs():
        date, daily_rows = transfer_rows(directory)
        if date in dates:
            raise ValueError(f'Duplicate operating date: {date}')
        dates.add(date)
        rows.extend(daily_rows)
    if not rows:
        raise ValueError('No eligible transfers found')
    rows.sort(key=lambda row: (row['service_date'], row['station'], row['planned_departure'],
                               row['incoming_trip_id']))
    output = args.output or DEFAULT_OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows):,} transfers across {len(dates)} operating days to {output}')


if __name__ == '__main__':
    main()
