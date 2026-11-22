"""Generate comparable GTFS opportunity/IST-coverage audits for two Luzern ODs.

Prepared only: writing this file does not run an experiment. Python >=3.9 and
pandas are required (the project's existing requirements.txt is sufficient).

Run later from the project root, using the installed Python with pandas:
  /opt/anaconda3/bin/python3 src/evaluation/screen_routing_ods.py
  /opt/anaconda3/bin/python3 src/evaluation/screen_routing_ods.py \
      --config experiments/configs/od_screening_v1.json --output outputs/od_screening/run_2
Optional tests, also not executed during code preparation:
  /opt/anaconda3/bin/python3 -m unittest discover -s tests -p test_screen_routing_ods.py

Scope: active non-frequency rail services, direct or one within-station transfer
at ANY discovered shared station; explicit active type-2 rules only. No guessed
walking times or cross-station walking. Read full stop sequences for all relevant
origin/destination trips; do not use the Bern/Zurich cropped timetable.

Pareto objectives: minimize arrival minus request earliest departure, minimize
transfer count, maximize scheduled slack. Direct journeys use +infinity ONLY as
a structural no-transfer sentinel, never as a claim of zero operational risk.
Historical observations annotate coverage after schedule-only candidate and
frontier generation; cancellation never removes a scheduled alternative.

Outputs, produced only upon execution: scheduled_candidates.csv, request_metrics.csv,
frontier_memberships.csv, matched_visits.csv, event_coverage.csv,
candidate_coverage.csv, paired_requests.csv, excluded_trips.csv, summary.json,
report_zh.md and manifest.json. A new output directory is required. Incomplete
runs retain a manifest with status=failed; they never silently overwrite v1.

Selection is a provisional discovery-day recommendation, not a fitted risk model
or a final out-of-sample result. Predeclared coverage gates are applied to both
ODs. If eligible ODs trade off opportunity against coverage, report no unique
winner. This operating day must not later serve as the final held-out test set.
"""

import argparse
import bisect
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from src.data.validate_delay_links import (  # noqa: E402
    active_services, attach_observation, read_csv, resolve_station,
    seconds, specificity, station_maps,
)
from src.evaluation.decision_opportunity import boundary_times, clock  # noqa: E402


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def dump_csv(path, rows, empty_fields=('status',)):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else list(empty_fields)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': result.hexdigest()}


def validate_config(config):
    day = datetime.strptime(config['service_date'], '%Y%m%d')
    start, end = seconds(config['departure_start']), seconds(config['departure_end_exclusive'])
    windows = config['windows_minutes']
    if (start is None or end is None or start >= end or not windows
            or len(windows) != len(set(windows))
            or any(not isinstance(w, int) or w <= 0 or w * 60 > end - start for w in windows)
            or config['primary_window_minutes'] not in windows):
        raise ValueError('Invalid departure domain/search windows')
    for field in ('request_step_seconds', 'max_journey_minutes', 'max_transfer_minutes', 'chunksize'):
        if not isinstance(config[field], int) or config[field] <= 0:
            raise ValueError('Expected positive integer: ' + field)
    if config['request_lead_minutes'] < 0 or len(config['origins']) != 2:
        raise ValueError('Expected two origins and a nonnegative request lead')
    names = [x['name'] for x in config['origins']] + [config['destination']['name']]
    if len(set(names)) != 3:
        raise ValueError('Origins and destination must differ')
    for key, value in config['selection'].items():
        if key.endswith('_rate') or key.endswith('_coverage'):
            if not 0 <= value <= 1:
                raise ValueError('Selection coverage thresholds must be in [0,1]')
    if config['selection']['minimum_tradeoff_requests'] < 1:
        raise ValueError('Require at least one structural tradeoff request')
    if config['evaluation_mode'] != 'retrospective_schedule_based':
        raise ValueError('This script assesses one-day retrospective structure/coverage, not strict as-of prediction')
    return day, start, end


def station_id(spec, stops):
    """Fail on ambiguous station names; allow an explicit parent station ID."""
    if spec.get('station_id'):
        sid = spec['station_id']
        if sid not in stops or stops[sid].get('location_type') != '1':
            raise ValueError('Configured station_id must identify a GTFS parent station: ' + sid)
        return sid
    ids = [sid for sid, r in stops.items()
           if r.get('location_type') == '1' and r['stop_name'] == spec['name']]
    if len(ids) != 1:
        raise ValueError('Set an explicit station_id for %r; exact parent-name matches: %r' % (spec['name'], ids))
    return ids[0]


STOP_TIME_COLUMNS = ['trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time', 'pickup_type', 'drop_off_type']


def stop_time_chunks(feed, config):
    return pd.read_csv(feed / 'stop_times.txt', usecols=STOP_TIME_COLUMNS, dtype=str,
                       na_filter=False, chunksize=config['chunksize'])


def cache_endpoint_stop_times(feed, config, roots, endpoint_ids):
    endpoint_stops = {stop for stop, root in roots.items() if root in endpoint_ids}
    trip_ids = set()
    scanned = 0
    print('Indexing endpoint trips in the shared GTFS feed', flush=True)
    for chunk in stop_time_chunks(feed, config):
        scanned += len(chunk)
        trip_ids.update(chunk.loc[chunk.stop_id.isin(endpoint_stops), 'trip_id'])
    print('Caching complete stop sequences for endpoint trips', flush=True)
    frames = [chunk.loc[chunk.trip_id.isin(trip_ids)].copy()
              for chunk in stop_time_chunks(feed, config)]
    return pd.concat(frames, ignore_index=True), scanned


def load_timetable(feed, day, config, stops, roots, endpoint_ids, cache=None):
    """Stream large GTFS tables once; retain complete relevant rail trips."""
    feed_info = list(read_csv(feed / 'feed_info.txt'))
    if len(feed_info) != 1:
        raise ValueError('Expected one feed_info record')
    info = feed_info[0]
    date = day.strftime('%Y%m%d')
    if not info['feed_start_date'] <= date <= info['feed_end_date']:
        raise ValueError('Operating date is outside feed coverage')
    active = active_services(feed, day)
    routes = {r['route_id']: r for r in read_csv(feed / 'routes.txt')
              if int(r['route_type']) == 2 or 100 <= int(r['route_type']) <= 117}
    frequency_ids = ({r['trip_id'] for r in read_csv(feed / 'frequencies.txt')}
                     if (feed / 'frequencies.txt').is_file() else set())
    trips = {}
    for chunk in pd.read_csv(feed / 'trips.txt', dtype=str, na_filter=False, chunksize=config['chunksize']):
        selected = chunk.loc[chunk.service_id.isin(active) & chunk.route_id.isin(routes)
                             & ~chunk.trip_id.isin(frequency_ids)]
        for r in selected.to_dict('records'):
            if r['trip_id'] in trips:
                raise ValueError('Duplicate active trip_id')
            trips[r['trip_id']] = r
    frames, selected_trips = [], set()
    counts = Counter()
    if cache is None:
        chunks = stop_time_chunks(feed, config)
    else:
        key = (feed, frozenset(endpoint_ids))
        if key not in cache:
            cache[key] = cache_endpoint_stop_times(feed, config, roots, endpoint_ids)
        cached_rows, scanned = cache[key]
        chunks = (cached_rows,)
    for chunk in chunks:
        counts['all_stop_times_scanned'] += len(chunk)
        chosen = chunk.loc[chunk.trip_id.isin(trips)].copy()
        counts['active_nonfrequency_rail_stop_times'] += len(chosen)
        if chosen.empty:
            continue
        chosen['station_stop_id'] = chosen.stop_id.map(roots)
        if chosen.station_stop_id.isna().any():
            raise ValueError('Unknown stop_id in active rail stop times')
        selected_trips.update(chosen.loc[chosen.station_stop_id.isin(endpoint_ids), 'trip_id'])
        frames.append(chosen)
    if not frames:
        raise ValueError('No active rail stop times')
    if cache is not None:
        counts['cached_endpoint_stop_times'] = counts['all_stop_times_scanned']
        counts['all_stop_times_scanned'] = scanned
        counts['active_endpoint_rail_stop_times'] = counts.pop('active_nonfrequency_rail_stop_times')
    all_rail = pd.concat(frames, ignore_index=True)
    del frames
    selected = all_rail.loc[all_rail.trip_id.isin(selected_trips)]
    by_trip = defaultdict(list)
    for r in selected.to_dict('records'):
        tid, stop = r['trip_id'], stops[r['stop_id']]
        r.update(trips[tid])
        r.update(service_date=date, station=stops[r['station_stop_id']]['stop_name'],
                 platform_code=stop.get('platform_code', ''), route_short_name=routes[r['route_id']]['route_short_name'])
        r['original_trip_id'] = r.get('original_trip_id', '')
        r['stop_sequence'] = int(r['stop_sequence'])
        r['arrival_seconds'] = seconds(r['arrival_time'])
        r['departure_seconds'] = seconds(r['departure_time'])
        by_trip[tid].append(r)
    del all_rail, selected
    excluded = []
    for tid, visits in list(by_trip.items()):
        visits.sort(key=lambda r: r['stop_sequence'])
        reason = None
        if len({r['stop_sequence'] for r in visits}) != len(visits) or any(r['stop_sequence'] < 0 for r in visits):
            reason = 'duplicate_or_negative_stop_sequence'
        elif any(r['arrival_seconds'] is None or r['departure_seconds'] is None for r in visits):
            reason = 'missing_schedule_times_no_interpolation'
        elif any(r['arrival_seconds'] > r['departure_seconds'] for r in visits):
            reason = 'arrival_after_departure'
        elif any(a['departure_seconds'] > b['arrival_seconds'] for a, b in zip(visits, visits[1:])):
            reason = 'nonmonotone_trip_chronology'
        if reason:
            excluded.append({'trip_id': tid, 'reason': reason})
            del by_trip[tid]
    counts.update(active_service_ids=len(active), active_nonfrequency_rail_trips=len(trips),
                  endpoint_trip_ids=len(selected_trips), valid_endpoint_trips=len(by_trip),
                  excluded_endpoint_trips=len(excluded))
    return by_trip, active, info, dict(counts), excluded


def visit_key(row):
    return (row['trip_id'], int(row['stop_sequence']))


@dataclass
class Leg:
    start: dict
    end: dict
    stations: tuple


def make_leg(visits, i, j):
    a, b = visits[i], visits[j]
    if a['pickup_type'] not in ('', '0') or b['drop_off_type'] not in ('', '0'):
        return None
    if a['departure_seconds'] >= b['arrival_seconds']:
        return None
    path = tuple(k for k, _ in groupby(r['station_stop_id'] for r in visits[i:j + 1]))
    if len(set(path)) != len(path):
        return None  # Exclude loops; allow adjacent entries within one station.
    return Leg(a, b, path)


class TransferRules:
    def __init__(self, feed, active, by_trip, roots):
        self.index, self.cache = defaultdict(list), {}
        tids = set(by_trip)
        route_ids = {r[0]['route_id'] for r in by_trip.values()}
        stop_ids = {v['stop_id'] for visits in by_trip.values() for v in visits}
        relevant = stop_ids | {roots[s] for s in stop_ids} | {''}
        self.counts = Counter()
        for line, r in enumerate(read_csv(feed / 'transfers.txt'), 2):
            self.counts['scanned'] += 1
            for field in ('service_id', 'from_trip_id', 'to_trip_id', 'from_route_id', 'to_route_id'):
                r.setdefault(field, '')
            if r['service_id'] and r['service_id'] not in active:
                continue
            if any(r[side + '_trip_id'] and r[side + '_trip_id'] not in tids for side in ('from', 'to')):
                continue
            if any(r[side + '_route_id'] and r[side + '_route_id'] not in route_ids for side in ('from', 'to')):
                continue
            if r['from_stop_id'] not in relevant or r['to_stop_id'] not in relevant:
                continue
            # Empty endpoints are meaningful for linked trips, not ordinary rules.
            if (not r['from_stop_id'] or not r['to_stop_id']) and r['transfer_type'] not in ('4', '5'):
                raise ValueError('Ordinary transfer rule has an empty endpoint')
            r['source_line'] = line
            self.index[(r['from_stop_id'], r['to_stop_id'])].append(r)
            self.counts['retained_active_relevant'] += 1

    def choose(self, incoming, outgoing):
        key = (incoming['trip_id'], incoming['stop_id'], outgoing['trip_id'], outgoing['stop_id'])
        if key in self.cache:
            return self.cache[key]
        found = []
        for a in {incoming['stop_id'], incoming['station_stop_id'], ''}:
            for b in {outgoing['stop_id'], outgoing['station_stop_id'], ''}:
                for r in self.index.get((a, b), []):
                    if any(r[side + '_' + field] and r[side + '_' + field] != row[field]
                           for side, row in [('from', incoming), ('to', outgoing)]
                           for field in ('trip_id', 'route_id')):
                        continue
                    found.append(r)
        result = (None, 'no_explicit_rule')
        if found:
            top = [r for r in found if specificity(r) == max(map(specificity, found))]
            if len({(r['transfer_type'], r['min_transfer_time']) for r in top}) != 1:
                result = (None, 'conflicting_rules')
            else:
                r = min(top, key=lambda x: x['source_line'])
                if r['transfer_type'] != '2':
                    result = (None, 'unsupported_type_' + r['transfer_type'])
                elif not r['min_transfer_time'] or int(r['min_transfer_time']) < 0:
                    raise ValueError('Invalid minimum transfer time')
                else:
                    result = (r, 'explicit_type_2')
        self.cache[key] = result
        return result


def build_candidates(by_trip, origin_ids, destination_id, rules, start, end, config):
    max_duration, max_gap = config['max_journey_minutes'] * 60, config['max_transfer_minutes'] * 60
    to_destination = defaultdict(list)
    for visits in by_trip.values():
        for j, last in enumerate(visits):
            if last['station_stop_id'] != destination_id:
                continue
            for i in range(j):
                leg = make_leg(visits, i, j)
                if leg and leg.start['station_stop_id'] != destination_id:
                    if leg.end['arrival_seconds'] - leg.start['departure_seconds'] <= max_duration:
                        to_destination[leg.start['station_stop_id']].append(leg)
    for legs in to_destination.values():
        legs.sort(key=lambda leg: (leg.start['departure_seconds'], visit_key(leg.start), visit_key(leg.end)))
    times = {station: [leg.start['departure_seconds'] for leg in legs] for station, legs in to_destination.items()}
    result, counts, seen = [], Counter(), set()

    def add(first, second=None, rule=None):
        last = second.end if second else first.end
        keys = (visit_key(first.start), visit_key(first.end),
                visit_key(second.start) if second else None, visit_key(last))
        if keys in seen:
            return
        seen.add(keys)
        if last['arrival_seconds'] - first.start['departure_seconds'] > max_duration:
            return
        cid = hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:20]
        row = {'candidate_id': cid, 'origin_id': first.start['station_stop_id'],
               'origin': first.start['station'], 'destination': last['station'],
               'kind': 'one_transfer' if second else 'direct', 'transfers': int(second is not None),
               'dep': first.start['departure_seconds'], 'arr': last['arrival_seconds'],
               'departure': first.start['departure_time'], 'arrival': last['arrival_time'],
               'duration_seconds': last['arrival_seconds'] - first.start['departure_seconds'],
               'first_trip_id': first.start['trip_id'], 'second_trip_id': second.start['trip_id'] if second else '',
               'via': first.end['station'] if second else '',
               'via_station_id': first.end['station_stop_id'] if second else '',
               'planned_slack_seconds': None, 'min_transfer_seconds': None,
               '_events': [(first.start, 'departure'), (first.end, 'arrival')], '_transfer': None}
        if second:
            gap = second.start['departure_seconds'] - first.end['arrival_seconds']
            row.update(planned_slack_seconds=gap - int(rule['min_transfer_time']),
                       min_transfer_seconds=int(rule['min_transfer_time']), planned_transfer_seconds=gap,
                       from_platform=first.end['platform_code'], to_platform=second.start['platform_code'],
                       from_stop_id=first.end['stop_id'], to_stop_id=second.start['stop_id'],
                       transfer_rule_source_line=rule['source_line'],
                       transfer_arrival=first.end['arrival_time'], transfer_departure=second.start['departure_time'])
            row['_events'].extend([(second.start, 'departure'), (second.end, 'arrival')])
            row['_transfer'] = (first.end, second.start)
        result.append(row)

    for visits in by_trip.values():
        for i, first_stop in enumerate(visits):
            if first_stop['station_stop_id'] not in origin_ids or not start <= first_stop['departure_seconds'] < end:
                continue
            for j in range(i + 1, len(visits)):
                first = make_leg(visits, i, j)
                if not first or first.end['arrival_seconds'] - first.start['departure_seconds'] > max_duration:
                    continue
                via = first.end['station_stop_id']
                if via == destination_id:
                    add(first)
                    continue
                if destination_id in first.stations or via == first.start['station_stop_id']:
                    continue
                options = to_destination.get(via, [])
                departures = times.get(via, [])
                lo = bisect.bisect_left(departures, first.end['arrival_seconds'])
                hi = bisect.bisect_right(departures, first.end['arrival_seconds'] + max_gap)
                for second in options[lo:hi]:
                    if first.start['trip_id'] == second.start['trip_id']:
                        continue
                    if set(first.stations[:-1]) & set(second.stations[1:]):
                        counts['loop_rejected'] += 1
                        continue
                    if second.end['arrival_seconds'] - first.start['departure_seconds'] > max_duration:
                        continue
                    rule, reason = rules.choose(first.end, second.start)
                    if rule is None:
                        counts[reason] += 1
                        continue
                    if second.start['departure_seconds'] - first.end['arrival_seconds'] < int(rule['min_transfer_time']):
                        counts['below_min_transfer'] += 1
                        continue
                    add(first, second, rule)
    return sorted(result, key=lambda r: (r['origin_id'], r['dep'], r['arr'], r['candidate_id'])), dict(counts)


def profile(route, earliest):
    slack = route['planned_slack_seconds'] if route['transfers'] else math.inf
    return (route['arr'] - earliest, route['transfers'], slack)


def dominates(a, b):
    """Arrival/time and transfers minimized, slack maximized; one strict gain."""
    return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a != b


def frontier(routes, earliest):
    profiles = defaultdict(list)
    for r in routes:
        profiles[profile(r, earliest)].append(r)
    return {p: group for p, group in profiles.items()
            if not any(dominates(other, p) for other in profiles)}


def request_analysis(candidates, origin_ids, day, start, end, config):
    metrics, memberships = [], []
    primary_nd, primary_union = defaultdict(set), defaultdict(set)
    by_origin = {sid: [r for r in candidates if r['origin_id'] == sid] for sid in origin_ids}
    date_start = day.replace(tzinfo=ZoneInfo('Europe/Zurich'))
    for minutes in config['windows_minutes']:
        window, last = minutes * 60, end - minutes * 60
        grid = list(range(start, last + 1, config['request_step_seconds']))
        # Union of BOTH origins' boundaries: same comparison requests for both.
        boundaries = boundary_times(candidates, start, last, window)
        for mode, stamps in [('grid', grid), ('boundary', boundaries)]:
            for t in stamps:
                request_key = '%s-W%d-%s' % (mode, minutes, clock(t))
                for sid in origin_ids:
                    pool = [r for r in by_origin[sid] if t <= r['dep'] < t + window]
                    nd = frontier(pool, t)
                    nd_routes = [r for group in nd.values() for r in group]
                    nd_transfer = [r for r in nd_routes if r['transfers']]
                    n_transfer_profiles = sum(p[1] > 0 for p in nd)
                    direct = [r for r in pool if not r['transfers']]
                    transfer = [r for r in pool if r['transfers']]
                    metrics.append({'request_key': request_key, 'origin_id': sid, 'mode': mode,
                        'earliest_departure': clock(t), 'window_minutes': minutes,
                        'as_of_time': (date_start + timedelta(seconds=t - config['request_lead_minutes'] * 60)).isoformat(),
                        'candidate_count': len(pool), 'direct_count': len(direct), 'transfer_count': len(transfer),
                        'nd_profile_count': len(nd), 'nd_route_count': len(nd_routes),
                        'nd_transfer_profile_count': n_transfer_profiles, 'nd_transfer_route_count': len(nd_transfer),
                        'structural_tradeoff': bool(n_transfer_profiles and len(nd) >= 2),
                        'multiple_nd_transfer_profiles': n_transfer_profiles >= 2,
                        'transfer_faster_than_direct': bool(direct and transfer and
                            min(r['arr'] for r in transfer) < min(r['arr'] for r in direct)),
                        'nd_candidate_ids': json.dumps(sorted(r['candidate_id'] for r in nd_routes))})
                    for r in nd_routes:
                        memberships.append({'request_key': request_key, 'origin_id': sid, 'mode': mode,
                            'window_minutes': minutes, 'candidate_id': r['candidate_id'],
                            'total_seconds_including_wait': r['arr'] - t, 'transfers': r['transfers'],
                            'planned_slack_seconds': r['planned_slack_seconds'],
                            'direct_slack_unconstrained': r['transfers'] == 0})
                    if mode == 'grid' and minutes == config['primary_window_minutes']:
                        primary_union[sid].update(r['candidate_id'] for r in pool)
                        primary_nd[sid].update(r['candidate_id'] for r in nd_transfer)
    return metrics, memberships, primary_union, primary_nd


def event_key(row, event_type):
    return visit_key(row) + (event_type,)


def match_history(candidates, ist, aliases, day):
    visits = {visit_key(r): r for c in candidates for r, _ in c['_events']}
    keys = {(r['original_trip_id'], r['station_stop_id']) for r in visits.values() if r['original_trip_id']}
    journey_ids = {key[0] for key in keys}
    observations = defaultdict(list)
    stats = Counter()
    date_key = day.strftime('%d.%m.%Y')
    for line, r in enumerate(read_csv(ist, ';'), 2):
        stats['raw_rows_scanned'] += 1
        if r['BETRIEBSTAG'] != date_key or r['FAHRT_BEZEICHNER'] not in journey_ids:
            continue
        station = resolve_station(r, aliases)
        if (r['FAHRT_BEZEICHNER'], station) not in keys:
            continue
        r['source_line'] = line
        observations[(r['FAHRT_BEZEICHNER'], station)].append(r)
        stats['relevant_ist_rows'] += 1
    for r in visits.values():
        attach_observation(r, observations, day)
    uses = Counter(r.get('ist_source_line') for r in visits.values() if r['match_status'] == 'exact')
    for r in visits.values():
        if r['match_status'] == 'exact' and uses[r['ist_source_line']] > 1:
            r['match_status'] = 'reverse_ambiguous'
            r['arrival_real_seconds'] = r['departure_real_seconds'] = ''
    events = {}
    for c in candidates:
        for r, kind in c['_events']:
            key = event_key(r, kind)
            exact = r['match_status'] == 'exact'
            cancelled = exact and r.get('ist_FAELLT_AUS_TF') == 'true'
            not_stopping = exact and r.get('ist_DURCHFAHRT_TF') == 'true'
            real = exact and r.get(kind + '_real_seconds', '') != ''
            events[key] = {'trip_id': r['trip_id'], 'stop_sequence': r['stop_sequence'], 'event_type': kind,
                'station': r['station'], 'station_stop_id': r['station_stop_id'], 'match_status': r['match_status'],
                'source_line': r.get('ist_source_line', ''), 'strict_match': exact,
                'usable_REAL': real, 'known_cancelled': cancelled, 'known_not_stopping': not_stopping,
                'known_event': real or cancelled or not_stopping,
                'raw_status': r.get('ist_' + ('AN_PROGNOSE_STATUS' if kind == 'arrival' else 'AB_PROGNOSE_STATUS'), '')}
    return visits, events, dict(stats)


def connection_status(incoming, outgoing, events):
    pair = [events[event_key(incoming, 'arrival')], events[event_key(outgoing, 'departure')]]
    if any(e['known_cancelled'] for e in pair):
        return 'cancelled'
    if any(e['known_not_stopping'] for e in pair):
        return 'not_stopping'
    if all(e['usable_REAL'] for e in pair):
        return 'usable_REAL_pair'  # No failure-rate-based OD selection.
    return 'unknown'


def coverage(candidates, events):
    required = {event_key(r, kind) for c in candidates for r, kind in c['_events']}
    rows = [events[k] for k in required]
    pairs = {tuple(visit_key(r) for r in c['_transfer']): c['_transfer']
             for c in candidates if c['_transfer']}
    labels = Counter(connection_status(a, b, events) for a, b in pairs.values())
    return {'unique_required_events': len(rows),
            'strict_match_count': sum(e['strict_match'] for e in rows),
            'strict_match_coverage': ratio(sum(e['strict_match'] for e in rows), len(rows)),
            'usable_REAL_count': sum(e['usable_REAL'] for e in rows),
            'real_event_coverage': ratio(sum(e['usable_REAL'] for e in rows), len(rows)),
            'known_event_count': sum(e['known_event'] for e in rows),
            'known_event_coverage': ratio(sum(e['known_event'] for e in rows), len(rows)),
            'cancelled_event_count': sum(e['known_cancelled'] for e in rows),
            'not_stopping_event_count': sum(e['known_not_stopping'] for e in rows),
            'unique_transfer_pairs': len(pairs), 'transfer_pair_status_counts': dict(labels),
            'transfer_label_coverage': ratio(len(pairs) - labels['unknown'], len(pairs))}


def summarize_od(sid, metrics, candidates, events, primary_union, primary_nd, config):
    requests = [r for r in metrics if r['origin_id'] == sid and r['mode'] == 'grid'
                and r['window_minutes'] == config['primary_window_minutes']]
    all_routes = [r for r in candidates if r['origin_id'] == sid]
    primary = [r for r in all_routes if r['candidate_id'] in primary_union[sid]]
    nd = [r for r in all_routes if r['candidate_id'] in primary_nd[sid]]
    return {'origin_id': sid, 'scheduled_candidates': len(all_routes),
        'candidate_kind_counts': dict(Counter(r['kind'] for r in all_routes)),
        'transfer_station_counts': dict(Counter(r['via'] for r in all_routes if r['transfers'])),
        'primary_requests': len(requests),
        'nonempty_request_rate': ratio(sum(r['candidate_count'] > 0 for r in requests), len(requests)),
        'mean_nd_transfer_profiles': ratio(sum(r['nd_transfer_profile_count'] for r in requests), len(requests)),
        'mean_nd_transfer_routes': ratio(sum(r['nd_transfer_route_count'] for r in requests), len(requests)),
        'tradeoff_requests': sum(r['structural_tradeoff'] for r in requests),
        'tradeoff_request_rate': ratio(sum(r['structural_tradeoff'] for r in requests), len(requests)),
        'multiple_nd_transfer_profile_requests': sum(r['multiple_nd_transfer_profiles'] for r in requests),
        'transfer_faster_than_direct_requests': sum(r['transfer_faster_than_direct'] for r in requests),
        'all_candidate_coverage': coverage(all_routes, events),
        'primary_candidate_coverage': coverage(primary, events),
        'nd_transfer_candidate_coverage': coverage(nd, events)}


def select_od(summaries, policy):
    eligible, reasons = [], {}
    for name, row in summaries.items():
        cov = row['nd_transfer_candidate_coverage']
        checks = {
            'low_request_coverage': (row['nonempty_request_rate'], policy['minimum_nonempty_request_rate']),
            'low_nd_REAL_coverage': (cov['real_event_coverage'], policy['minimum_nd_real_event_coverage']),
            'low_nd_label_coverage': (cov['transfer_label_coverage'], policy['minimum_nd_transfer_label_coverage']),
            'too_few_tradeoff_requests': (row['tradeoff_requests'], policy['minimum_tradeoff_requests'])}
        reasons[name] = [key for key, (value, threshold) in checks.items() if value is None or value < threshold]
        if not reasons[name]:
            eligible.append(name)
    answer = {'status': 'no_eligible_od', 'recommended_origin': None, 'gate_failures': reasons,
              'selection_scope': 'provisional_discovery_day; require new held-out dates before formal evaluation claims'}
    if len(eligible) == 1:
        answer.update(status='provisional_selected', recommended_origin=eligible[0])
    elif len(eligible) == 2:
        def values(name):
            row = summaries[name]
            cov = row['nd_transfer_candidate_coverage']
            return (row['mean_nd_transfer_profiles'], cov['real_event_coverage'], cov['transfer_label_coverage'])
        a, b = eligible
        va, vb = values(a), values(b)
        if va == vb:
            answer['status'] = 'tie'
        elif all(x >= y for x, y in zip(va, vb)):
            answer.update(status='provisional_selected', recommended_origin=a)
        elif all(y >= x for x, y in zip(va, vb)):
            answer.update(status='provisional_selected', recommended_origin=b)
        else:
            answer['status'] = 'opportunity_coverage_tradeoff_requires_review'
    return answer


def public_candidate(row):
    result = {k: v for k, v in row.items() if not k.startswith('_')}
    result['required_event_keys'] = json.dumps([event_key(r, kind) for r, kind in row['_events']])
    return result


def make_report(summary):
    def pct(value):
        return 'N/A' if value is None else '%.2f%%' % (100 * value)
    lines = ['# Luzern 候选 OD 筛选报告', '',
        '运营日：%s；GTFS 版本：%s。评估类型：retrospective_schedule_based。' %
        (summary['operating_date'], summary['feed_info']['feed_version']), '',
        '两个 OD 共用请求时刻、最早出发网格、搜索窗口和候选规则。主窗口为 %d 分钟。' % summary['config']['primary_window_minutes'], '',
        '| OD | 主请求数 | 非空请求率 | 平均非支配换乘剖面数 | 权衡请求率 | ND REAL事件覆盖率 | ND已知标签覆盖率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, row in summary['ods'].items():
        cov = row['nd_transfer_candidate_coverage']
        lines.append('| %s → %s | %d | %s | %.3f | %s | %s | %s |' %
                     (name, summary['config']['destination']['name'], row['primary_requests'],
                      pct(row['nonempty_request_rate']), row['mean_nd_transfer_profiles'],
                      pct(row['tradeoff_request_rate']), pct(cov['real_event_coverage']), pct(cov['transfer_label_coverage'])))
    lines.extend(['', '## 预先固定的选择规则', '',
        '- 在全部主请求上统计机会，空请求计零；不只保留两个 OD 都有候选的有利子集。',
        '- 机会按不同的非支配目标剖面计数，避免相同指标的重复车次放大结果；同时输出实际非支配路线数。',
        '- 先应用配置中的非空请求率、REAL覆盖率、标签覆盖率和最少权衡请求门槛。',
        '- 仅一个 OD 通过则暂选它；两个都通过时，只有在平均非支配换乘剖面数、REAL覆盖率、标签覆盖率上均不差且至少一项更好才推荐。各有优势或并列时不强选。', '',
        '选择状态：`%s`；建议优先研究的起点：`%s`。' %
        (summary['selection']['status'], summary['selection']['recommended_origin']), '',
        '门槛未通过原因：', '```json', json.dumps(summary['selection']['gate_failures'], ensure_ascii=False, indent=2), '```', '',
        '## 解释边界', '',
        '- 非支配目标为：总计划耗时（含起点等车）越小越好、换乘次数越少越好、计划换乘余量越大越好。直达在余量维度比较时视为不受换乘约束，不能解释为零运营风险。',
        '- 不同线路的相同余量并不保证相同真实风险；本分析只筛选结构性权衡机会，没有拟合概率或证明最优推荐会改善。',
        '- 从原始 GTFS 提取完整相关铁路车次，枚举所有共享换乘站的直达/一次换乘；不是全模式、任意多次换乘或跨站步行路由。只用明确有效 type-2 规则；不对缺失时刻插值，异常完整车次另列。',
        '- 历史数据只在候选与非支配集合固定后用于覆盖率审计，不用于删除取消路线或挑选低失败率 OD。没有历史数据也保留计划候选。',
        '- 事件覆盖按唯一“车次、停站序号、到站/离站”去重；连接标签覆盖按唯一前后车换乘停站组合去重；不把重复请求计作额外历史样本。',
        '- 取消/通过不停属于已知结果，计入已知事件及标签覆盖，但不是 REAL 时间。REAL 覆盖与已知结果覆盖分别报告，缺失与预测不补为零延误。',
        '- ND 覆盖率仅针对主请求网格中出现过的非支配换乘路线之并集；同时保留全部候选和主请求全部候选覆盖率，避免隐去分母差异。',
        '- 合成请求不是乘客需求样本；同日大量请求仍只是一日数据。该日用于场景发现，正式 Routing Evaluation 必须另用未参与选择的日期。',
        '- 可用性门槛是试验规则，不是统计可靠性保证；正式选择还应在更多发现/验证日复核。无法确认发布时刻，因此不声称严格历史在线回测。', '',
        '逐请求及配对比较见 request_metrics.csv、paired_requests.csv；非支配成员见 frontier_memberships.csv；源文件哈希与运行状态见 manifest.json。', ''])
    return '\n'.join(lines)


def run(config, config_path, output_override=None, cache=None):
    day, start, end = validate_config(config)
    output = resolve_path(output_override or config['output_directory'])
    if output.exists():
        raise FileExistsError('Choose a new output directory: ' + str(output))
    feed, ist = resolve_path(config['feed_directory']), resolve_path(config['ist_file'])
    required = ['stops.txt', 'routes.txt', 'trips.txt', 'stop_times.txt', 'calendar.txt',
                'calendar_dates.txt', 'transfers.txt', 'feed_info.txt']
    for path in [feed / name for name in required] + [ist]:
        if not path.is_file():
            raise FileNotFoundError(str(path))
    output.mkdir(parents=True)
    manifest = {'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                'config': config, 'config_file': str(config_path), 'model_fitted': False}
    dump_json(output / 'manifest.json', manifest)
    try:
        print('Loading full active rail schedules for both origins and Luzern', flush=True)
        stops = {r['stop_id']: r for r in read_csv(feed / 'stops.txt')}
        roots, aliases = station_maps(stops)
        origins = {s['name']: station_id(s, stops) for s in config['origins']}
        destination = station_id(config['destination'], stops)
        if len(set(origins.values()) | {destination}) != 3:
            raise ValueError('Station IDs must identify three different stations')
        by_trip, active, info, schedule_stats, excluded = load_timetable(
            feed, day, config, stops, roots, set(origins.values()) | {destination}, cache)
        rules = TransferRules(feed, active, by_trip, roots)
        candidates, candidate_exclusions = build_candidates(
            by_trip, set(origins.values()), destination, rules, start, end, config)
        # Frontier decisions use only planned fields and are finalized before IST.
        metrics, memberships, primary_union, primary_nd = request_analysis(
            candidates, list(origins.values()), day, start, end, config)
        print('Auditing historical coverage without changing scheduled candidates', flush=True)
        visits, events, history_stats = match_history(candidates, ist, aliases, day)
        summaries = {name: summarize_od(sid, metrics, candidates, events, primary_union, primary_nd, config)
                     for name, sid in origins.items()}
        selection = select_od(summaries, config['selection'])
        primary = {sid: {r['request_key']: r for r in metrics if r['origin_id'] == sid
                        and r['mode'] == 'grid' and r['window_minutes'] == config['primary_window_minutes']}
                   for sid in origins.values()}
        names = list(origins)
        a, b = origins[names[0]], origins[names[1]]
        if set(primary[a]) != set(primary[b]):
            raise AssertionError('OD request grids differ')
        paired = []
        for key in sorted(primary[a]):
            x, y = primary[a][key], primary[b][key]
            if x['as_of_time'] != y['as_of_time']:
                raise AssertionError('OD request information cutoffs differ')
            paired.append({'request_key': key, 'as_of_time': x['as_of_time'],
                'first_origin': names[0], 'second_origin': names[1],
                'first_candidate_count': x['candidate_count'], 'second_candidate_count': y['candidate_count'],
                'first_nd_transfer_profiles': x['nd_transfer_profile_count'],
                'second_nd_transfer_profiles': y['nd_transfer_profile_count'],
                'both_nonempty': bool(x['candidate_count'] and y['candidate_count'])})
        summary = {'experiment_id': config['experiment_id'], 'operating_date': config['service_date'],
                   'config': config, 'feed_info': info, 'resolved_station_ids': {**origins, config['destination']['name']: destination},
                   'schedule_scan': schedule_stats, 'transfer_rules': dict(rules.counts),
                   'candidate_exclusions': candidate_exclusions, 'history_scan': history_stats,
                   'ods': summaries, 'selection': selection,
                   'historical_outcomes_used_for_candidate_generation_or_frontier': False,
                   'risk_probability_estimated': False}
        dump_csv(output / 'scheduled_candidates.csv', [public_candidate(r) for r in candidates],
                 ('candidate_id', 'origin_id', 'kind', 'departure', 'arrival'))
        dump_csv(output / 'request_metrics.csv', metrics)
        dump_csv(output / 'frontier_memberships.csv', memberships, ('request_key', 'origin_id', 'candidate_id'))
        dump_csv(output / 'matched_visits.csv', visits.values(), ('trip_id', 'stop_sequence', 'match_status'))
        dump_csv(output / 'event_coverage.csv', events.values(), ('trip_id', 'stop_sequence', 'event_type'))
        dump_csv(output / 'candidate_coverage.csv', [dict(candidate_id=c['candidate_id'], origin_id=c['origin_id'],
                 **coverage([c], events)) for c in candidates], ('candidate_id', 'origin_id'))
        dump_csv(output / 'paired_requests.csv', paired)
        dump_csv(output / 'excluded_trips.csv', excluded, ('trip_id', 'reason'))
        dump_json(output / 'summary.json', summary)
        (output / 'report_zh.md').write_text(make_report(summary), encoding='utf-8')
        inputs = [feed / name for name in required] + [ist, config_path.resolve(), Path(__file__).resolve(),
                  ROOT / 'src/data/validate_delay_links.py', ROOT / 'src/evaluation/decision_opportunity.py']
        if (feed / 'frequencies.txt').is_file():
            inputs.append(feed / 'frequencies.txt')
        manifest.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        inputs=[digest(p) for p in inputs],
                        outputs=[digest(p) for p in sorted(output.iterdir()) if p.name != 'manifest.json'])
        dump_json(output / 'manifest.json', manifest)
        print(json.dumps({'selection': selection, 'output': str(output)}, ensure_ascii=False, indent=2))
        return summary
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        dump_json(output / 'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/configs/od_screening_v1.json')
    parser.add_argument('--output', help='New output directory; project-relative or absolute')
    parser.add_argument('--batch-configs', type=Path, nargs='+',
                        help='Run daily configurations in one process with a shared GTFS stop-time cache')
    args = parser.parse_args()
    if args.batch_configs:
        if args.output:
            parser.error('--batch-configs uses each configuration’s output_directory')
        cache = {}
        for config_path in args.batch_configs:
            config = json.loads(config_path.read_text(encoding='utf-8'))
            run(config, config_path, cache=cache)
        return
    config = json.loads(args.config.read_text(encoding='utf-8'))
    run(config, args.config, args.output)


if __name__ == '__main__':
    main()
