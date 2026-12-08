"""Build the Biel/Bienne–Luzern one-transfer sample from GTFS and daily IST."""

import argparse
import hashlib
import json
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from src.evaluation.screen_routing_ods import (  # noqa: E402
    TransferRules, build_candidates, connection_status, event_key, load_timetable,
    match_history, read_csv, seconds, station_id, station_maps,
)


DEFAULT_OUTPUT = ROOT / 'data/processed/historical_transfers_sample.parquet'
SAMPLE_DAYS = (
    ('20261017', '20261014'),
    ('20261104', '20261101'),
    ('20261122', '20261118'),
)
GTFS = ROOT / 'data/raw/gtfs'
STATIONS = ('Bern', 'Olten')
IST_FIELDS = {
    'arrival': ('ANKUNFTSZEIT', 'AN_PROGNOSE'),
    'departure': ('ABFAHRTSZEIT', 'AB_PROGNOSE'),
}


def side_fields(visit, event, side):
    scheduled, reported = IST_FIELDS[side]
    train = 'incoming' if side == 'arrival' else 'outgoing'
    raw_time = visit.get('ist_' + reported) or None
    return {
        f'{train}_trip_id': visit['trip_id'],
        f'{train}_stop_sequence': visit['stop_sequence'],
        f'{train}_stop_id': visit['stop_id'],
        f'{train}_planned_platform': visit['platform_code'] or None,
        f'{train}_train_number': visit['trip_short_name'] or None,
        f'{train}_journey_id': visit['original_trip_id'] or None,
        f'planned_{side}': visit[side + '_time'],
        f'actual_{side}': raw_time if event['usable_REAL'] else None,
        f'{side}_match_status': event['match_status'],
        f'{side}_time_status': event['raw_status'] or None,
        f'{side}_cancelled': event['known_cancelled'],
        f'{side}_not_stopping': event['known_not_stopping'],
        f'{side}_ist_source_line': event['source_line'] or None,
        f'{side}_ist_journey_id': visit.get('ist_FAHRT_BEZEICHNER') or None,
        f'{side}_ist_train_number': visit.get('ist_LINIEN_ID') or None,
        f'{side}_ist_service_date': visit.get('ist_BETRIEBSTAG') or None,
        f'{side}_ist_bpuic': visit.get('ist_BPUIC') or None,
        f'{side}_ist_sloid': visit.get('ist_SLOID') or None,
        f'{side}_ist_planned': visit.get('ist_' + scheduled) or None,
        f'{side}_ist_reported': raw_time,
    }


def station_context(feed, origin_names=("Biel/Bienne",), destination_name="Luzern"):
    stops = {row['stop_id']: row for row in read_csv(feed / 'stops.txt')}
    roots, aliases = station_maps(stops)
    origins = {station_id({'name': name}, stops) for name in origin_names}
    destination = station_id({'name': destination_name}, stops)
    return stops, roots, aliases, origins, destination


def schedule_day(date, feed, config, cache=None, stations=None):
    day = datetime.strptime(date, '%Y%m%d')
    print(f'{date}: reading GTFS {feed.name}', flush=True)
    stops, roots, aliases, origins, destination = stations if stations is not None else station_context(feed)
    by_trip, active, info, _, _ = load_timetable(feed, day, config, stops, roots, origins | {destination}, cache)
    rules = TransferRules(feed, active, by_trip, roots)
    candidates, _ = build_candidates(by_trip, origins, destination, rules,
                                     seconds(config['departure_start']),
                                     seconds(config['departure_end_exclusive']), config)
    candidates = [row for row in candidates if row['via'] in STATIONS]
    if not candidates:
        raise ValueError(f'No scheduled transfers for {date}')

    return candidates, info['feed_version'], aliases


def transfer_key(date, arrival, departure, minimum):
    return date, event_key(arrival, 'arrival'), event_key(departure, 'departure'), minimum


def transfer_identifier(key):
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def match_day(date, ist, schedule):
    day = datetime.strptime(date, '%Y%m%d')
    with closing(read_csv(ist, ';')) as records:
        if next(records, {}).get('BETRIEBSTAG') != day.strftime('%d.%m.%Y'):
            raise ValueError(f'Expected a daily IST CSV for {date}: {ist}')
    print(f'{date}: matching {ist.name}', flush=True)
    candidates, version, aliases = schedule
    visits, events, _ = match_history(candidates, ist, aliases, day)
    # A station visit can match on the other time field alone. Require the
    # relevant IST planned time for each transfer event used in this sample.
    for (trip_id, sequence, side), event in events.items():
        if event['strict_match'] and not visits[trip_id, sequence].get('ist_' + IST_FIELDS[side][0]):
            event.update(match_status='missing_event_schedule', strict_match=False,
                         usable_REAL=False, known_cancelled=False, known_not_stopping=False)

    rows = {}
    for candidate in candidates:
        (origin_visit, _), _, _, (destination_visit, _) = candidate['_events']
        arrival, departure = candidate['_transfer']
        arrive = events[event_key(arrival, 'arrival')]
        depart = events[event_key(departure, 'departure')]
        minimum = candidate['min_transfer_seconds']
        key = transfer_key(date, arrival, departure, minimum)
        label = connection_status(arrival, departure, events)
        slack = None
        if label == 'usable_REAL_pair':
            slack = departure['departure_real_seconds'] - arrival['arrival_real_seconds'] - minimum
            label = 'insufficient_time' if slack < 0 else 'feasible'

        row = dict(
            transfer_id=transfer_identifier(key),
            service_date=date, origin=candidate['origin'], destination=candidate['destination'],
            station=candidate['via'], station_id=candidate['via_station_id'],
            origin_departure=candidate['departure'], destination_arrival=candidate['arrival'],
            origin_stop_sequence=origin_visit['stop_sequence'],
            destination_stop_sequence=destination_visit['stop_sequence'],
            gtfs_feed_version=version, ist_source_file=ist.name,
            mct_rule_source_line=candidate['transfer_rule_source_line'], min_transfer_seconds=minimum,
            planned_slack_seconds=candidate['planned_slack_seconds'], realized_slack_seconds=slack,
            matched=arrive['strict_match'] and depart['strict_match'], label=label,
        )
        row.update(side_fields(arrival, arrive, 'arrival'))
        row.update(side_fields(departure, depart, 'departure'))
        od_key = candidate['origin'], candidate['destination'], key
        if rows.setdefault(od_key, row) != row:
            raise ValueError(f'Conflicting duplicate transfer: {od_key}')
    return list(rows.values())


def read_day(date, feed, ist, config):
    return match_day(date, ist, schedule_day(date, feed, config))


def sample_inputs():
    return [(date, GTFS / f'gtfs_fp2026_{version}',
             GTFS / 'istdaten' / f'{datetime.strptime(date, "%Y%m%d"):%Y-%m-%d}_istdaten.csv')
            for date, version in SAMPLE_DAYS]


def transfer_frame(rows):
    frame = pd.DataFrame(rows)
    frame = frame.astype({name: 'Int64' for name in frame if name.endswith('_source_line')
                          or name.endswith('_stop_sequence') or name.endswith('_seconds')})
    return frame.sort_values(['service_date', 'station', 'planned_departure', 'transfer_id'])


def write_transfers(rows, output):
    frame = transfer_frame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        frame.to_parquet(temporary, index=False)
        temporary.replace(output)
    print(json.dumps({'Scheduled': len(frame), 'Matched': int(frame.matched.sum()),
                      'Labelled': int(frame.realized_slack_seconds.notna().sum()),
                      'Infeasible': int(frame.label.eq('insufficient_time').sum())}))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day', nargs=3, action='append', metavar=('YYYYMMDD', 'GTFS_DIR', 'IST_CSV'),
                        help='Operating day and input paths; repeat for each day. Defaults to the three sample days.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Parquet destination')
    args = parser.parse_args()
    inputs = [(date, Path(feed), Path(ist)) for date, feed, ist in args.day] if args.day else sample_inputs()
    if len({date for date, _, _ in inputs}) != len(inputs):
        parser.error('Operating dates must be unique')
    for date, feed, ist in inputs:
        if len(date) != 8 or not date.isascii() or not date.isdigit():
            parser.error(f'Expected YYYYMMDD for {date}')
        if not feed.is_dir() or not ist.is_file():
            parser.error(f'Missing GTFS directory or IST file for {date}: {feed}, {ist}')
    config_path = ROOT / 'experiments/configs/od_screening_v1.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    write_transfers((row for date, feed, ist in sorted(inputs) for row in read_day(date, feed, ist, config)),
                    args.output)


if __name__ == '__main__':
    main()
