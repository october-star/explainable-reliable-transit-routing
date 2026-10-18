"""Audit local GTFS/IST linkage and replay Bern–Zürich routes via Olten.

Requires pandas; run from the repository root:
    python src/data/validate_delay_links.py

This is a bounded feasibility audit, not a general routing engine. Candidates
come only from the schedule; historical outcomes are attached afterwards.
No fuzzy IDs, midnight corrections, imputation, or forecast-as-actual conversion.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('Bern', 'Zürich HB', 'Olten')


def read_csv(path, delimiter=','):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def seconds(value):
    if not value:
        return None
    h, m, s = map(int, value.split(':'))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError(value)
    return h * 3600 + m * 60 + s


def ist_seconds(value, day):
    if not value:
        return None
    fmt = '%d.%m.%Y %H:%M:%S' if len(value.split(':')) == 3 else '%d.%m.%Y %H:%M'
    return int((datetime.strptime(value, fmt) - day).total_seconds())


def active_services(feed, day):
    date_key = day.strftime('%Y%m%d')
    weekday = day.strftime('%A').lower()
    active = {r['service_id'] for r in read_csv(feed / 'calendar.txt')
              if r['start_date'] <= date_key <= r['end_date'] and r[weekday] == '1'}
    for chunk in pd.read_csv(feed / 'calendar_dates.txt', dtype=str,
                             na_filter=False, chunksize=500000):
        selected = chunk.loc[chunk['date'].eq(date_key)]
        active.update(selected.loc[selected.exception_type.eq('1'), 'service_id'])
        active.difference_update(selected.loc[selected.exception_type.eq('2'), 'service_id'])
    return active


def station_maps(stops):
    """Use explicit parent_station and didok metadata, never stop-name joins."""
    def root(sid):
        seen = set()
        while stops[sid]['parent_station']:
            if sid in seen:
                raise ValueError('Cycle in stop hierarchy')
            seen.add(sid)
            sid = stops[sid]['parent_station']
        return sid
    roots = {sid: root(sid) for sid in stops}
    aliases = defaultdict(set)
    for sid, r in stops.items():
        for alias in (sid, r['original_stop_id'], r['didok']):
            if alias:
                aliases[alias].add(roots[sid])
    return roots, aliases


def resolve_station(row, aliases):
    sloid = aliases.get(row['SLOID'], set()) if row['SLOID'] else set()
    code = row['BPUIC']
    bpuic = aliases.get(code, set())
    if not bpuic and code.isdigit() and len(code) == 9:
        bpuic = aliases.get(code[:7], set())
    if sloid and bpuic and sloid != bpuic:
        return None
    found = sloid or bpuic
    return next(iter(found)) if len(found) == 1 else None


def attach_observation(row, observations, day):
    matches = observations.get((row['original_trip_id'], row['station_stop_id']), [])
    row['identity_candidates'] = len(matches)
    row['match_status'] = 'missing' if not matches else 'ambiguous'
    # Repeated visits can be disambiguated only by all supplied scheduled times.
    def consistent(obs):
        pairs = [('ANKUNFTSZEIT', 'arrival_seconds'), ('ABFAHRTSZEIT', 'departure_seconds')]
        present = [(obs[a], row[b]) for a, b in pairs if obs[a]]
        return bool(present) and all(ist_seconds(a, day) == b for a, b in present)
    valid = [r for r in matches if consistent(r)]
    if len(matches) == 1:
        obs = matches[0]
    elif len(valid) == 1:
        obs = valid[0]
    else:
        return row
    row['match_status'] = 'exact' if consistent(obs) else 'schedule_mismatch'
    for k, v in obs.items():
        row['ist_' + k] = v
    for prefix, planned, observed, status in [
            ('arrival', 'ANKUNFTSZEIT', 'AN_PROGNOSE', 'AN_PROGNOSE_STATUS'),
            ('departure', 'ABFAHRTSZEIT', 'AB_PROGNOSE', 'AB_PROGNOSE_STATUS')]:
        plan = ist_seconds(obs[planned], day)
        actual = ist_seconds(obs[observed], day)
        row[prefix + '_schedule_difference_seconds'] = '' if plan is None else plan - row[prefix + '_seconds']
        row[prefix + '_ist_delay_seconds'] = '' if plan is None or actual is None else actual - plan
        # Preserve raw timestamps/statuses, but expose usable REAL times only on
        # unambiguous, schedule-consistent, non-cancelled stopping records.
        usable = (row['match_status'] == 'exact' and obs[status] == 'REAL'
                  and obs['FAELLT_AUS_TF'] != 'true' and obs['DURCHFAHRT_TF'] != 'true')
        row[prefix + '_real_seconds'] = actual if usable and actual is not None else ''
    return row


def specificity(rule):
    ft, tt = bool(rule['from_trip_id']), bool(rule['to_trip_id'])
    fr, tr = bool(rule['from_route_id']), bool(rule['to_route_id'])
    if ft and tt:
        return 6
    if (ft and tr) or (fr and tt):
        return 5
    if ft or tt:
        return 4
    if fr and tr:
        return 3
    return 2 if fr or tr else 1


def transfer_rule(incoming, outgoing, rules, active):
    applicable = []
    for a in {incoming['stop_id'], incoming['station_stop_id']}:
        for b in {outgoing['stop_id'], outgoing['station_stop_id']}:
            for rule in rules.get((a, b), []):
                if rule['service_id'] and rule['service_id'] not in active:
                    continue
                if any(rule[side + '_' + field] and rule[side + '_' + field] != row[field]
                       for side, row in [('from', incoming), ('to', outgoing)]
                       for field in ('trip_id', 'route_id')):
                    continue
                applicable.append(rule)
    if not applicable:
        # Deliberately exclude fallback assumptions from demonstrated candidates.
        return None, 'no_explicit_rule'
    rank = max(map(specificity, applicable))
    top = [r for r in applicable if specificity(r) == rank]
    meanings = {(r['transfer_type'], r['min_transfer_time']) for r in top}
    if len(meanings) != 1:
        return None, 'conflicting_rules'
    rule = top[0]
    if rule['transfer_type'] != '2' or not rule['min_transfer_time']:
        return None, 'type_' + rule['transfer_type']
    return rule, 'explicit_type_2'


def transfer_outcome(incoming, outgoing, minimum):
    planned = outgoing['departure_seconds'] - incoming['arrival_seconds']
    result = {'planned_transfer_seconds': planned,
              'min_transfer_seconds': minimum,
              'planned_slack_seconds': planned - minimum,
              'replay_transfer_seconds': '', 'replay_slack_seconds': '',
              'transfer_outcome': 'unknown'}
    for row in (incoming, outgoing):
        if row.get('match_status') == 'exact':
            if row.get('ist_FAELLT_AUS_TF') == 'true':
                result['transfer_outcome'] = 'cancelled'
                return result
            if row.get('ist_DURCHFAHRT_TF') == 'true':
                result['transfer_outcome'] = 'not_stopping'
                return result
    arrival = incoming.get('arrival_real_seconds', '')
    departure = outgoing.get('departure_real_seconds', '')
    if arrival != '' and departure != '':
        result['replay_transfer_seconds'] = departure - arrival
        result['replay_slack_seconds'] = departure - arrival - minimum
        result['transfer_outcome'] = 'feasible' if departure - arrival >= minimum else 'insufficient_time'
    return result


def candidate_routes(rows, rules, active):
    """Demonstrate Bern→Zürich direct or one transfer at Olten, full service day.

    Depart 06:00–22:00, journey <=180 minutes, transfer <=60 minutes;
    ordinary pickup/drop-off only. Not exhaustive network routing.
    """
    by_trip = defaultdict(list)
    for row in rows:
        by_trip[row['trip_id']].append(row)
    first, second, direct = [], [], []
    def legs(origin, destination):
        for visits in by_trip.values():
            for a in visits:
                for b in visits:
                    if (a['station'] == origin and b['station'] == destination
                            and a['stop_sequence'] < b['stop_sequence']
                            and a['pickup_type'] in ('', '0') and b['drop_off_type'] in ('', '0')
                            and a['departure_seconds'] < b['arrival_seconds']):
                        yield a, b
    first = list(legs('Bern', 'Olten'))
    second = list(legs('Olten', 'Zürich HB'))
    result, exclusions = [], Counter()
    def record(a, b, c=None, d=None, rule=None):
        end = d or b
        out = {'kind': 'one_transfer' if c else 'direct',
               'origin': 'Bern', 'destination': 'Zürich HB',
               'via': 'Olten' if c else '', 'departure': a['departure_time'],
               'arrival': end['arrival_time'],
               'duration_seconds': end['arrival_seconds'] - a['departure_seconds'],
               'first_trip_id': a['trip_id'], 'first_train': a['trip_short_name'],
               'first_journey_id': a['original_trip_id'],
               'second_trip_id': c['trip_id'] if c else '',
               'second_train': c['trip_short_name'] if c else '',
               'second_journey_id': c['original_trip_id'] if c else ''}
        events = [(a, 'departure'), (b, 'arrival')]
        if c:
            events.extend([(c, 'departure'), (d, 'arrival')])
            out.update({'transfer_arrival': b['arrival_time'], 'transfer_departure': c['departure_time'],
                        'from_stop_id': b['stop_id'], 'to_stop_id': c['stop_id'],
                        'from_platform': b['platform_code'], 'to_platform': c['platform_code'],
                        'rule_source_line': rule['source_line'],
                        'arrival_ist_line': b.get('ist_source_line', ''),
                        'departure_ist_line': c.get('ist_source_line', ''),
                        'arrival_delay_seconds': b.get('arrival_ist_delay_seconds', ''),
                        'departure_delay_seconds': c.get('departure_ist_delay_seconds', '')})
            out.update(transfer_outcome(b, c, int(rule['min_transfer_time'])))
        out['all_required_events_REAL'] = all(r.get(p + '_real_seconds', '') != '' for r, p in events)
        out['historical_route_status'] = 'unknown'
        if any(r.get('match_status') == 'exact' and
               (r.get('ist_FAELLT_AUS_TF') == 'true' or r.get('ist_DURCHFAHRT_TF') == 'true')
               for r, _ in events):
            out['historical_route_status'] = 'disrupted'
        elif out['all_required_events_REAL']:
            chronology = (b['arrival_real_seconds'] >= a['departure_real_seconds']
                          and (c is None or d['arrival_real_seconds'] >= c['departure_real_seconds']))
            out['historical_route_status'] = ('invalid_chronology' if not chronology else
                ('feasible' if c is None or out['transfer_outcome'] == 'feasible' else 'insufficient_transfer_time'))
        result.append(out)
    for a, b in legs('Bern', 'Zürich HB'):
        if 21600 <= a['departure_seconds'] < 79200 and b['arrival_seconds'] - a['departure_seconds'] <= 10800:
            record(a, b)
    for a, b in first:
        if not 21600 <= a['departure_seconds'] < 79200:
            continue
        for c, d in second:
            if a['trip_id'] == c['trip_id']:
                continue
            gap = c['departure_seconds'] - b['arrival_seconds']
            if not 0 <= gap <= 3600 or d['arrival_seconds'] - a['departure_seconds'] > 10800:
                continue
            rule, reason = transfer_rule(b, c, rules, active)
            if rule is None:
                exclusions[reason] += 1
                continue
            if gap < int(rule['min_transfer_time']):
                exclusions['below_minimum'] += 1
                continue
            record(a, b, c, d, rule)
    return result, dict(exclusions)


def run(feed, ist, timetable, trips_path, output, day):
    output.mkdir(parents=True, exist_ok=True)
    date_key = day.strftime('%Y%m%d')
    stops = {r['stop_id']: r for r in read_csv(feed / 'stops.txt')}
    roots, aliases = station_maps(stops)
    target_roots = {sid for sid, r in stops.items() if r['location_type'] == '1' and r['stop_name'] in NAMES}
    selected_stops = {sid for sid, root in roots.items() if root in target_roots}
    active = active_services(feed, day)
    trips = {r['trip_id']: r for r in read_csv(trips_path)}
    if any(r['service_date'] != date_key or r['service_id'] not in active for r in trips.values()):
        raise ValueError('Input rail trips contain wrong-date/inactive services')
    trips = {k: v for k, v in trips.items() if v['is_frequency_based'] != '1'}
    print('Loading scheduled visits to Bern, Zürich HB and Olten', flush=True)
    rows = []
    scanned = 0
    for chunk in pd.read_csv(feed / 'stop_times.txt', dtype=str, na_filter=False, chunksize=500000):
        scanned += len(chunk)
        chosen = chunk.loc[chunk.stop_id.isin(selected_stops) & chunk.trip_id.isin(trips)]
        for r in chosen.to_dict('records'):
            r.update(trips[r['trip_id']])
            stop = stops[r['stop_id']]
            r.update(station_stop_id=roots[r['stop_id']], station=stops[roots[r['stop_id']]]['stop_name'],
                     platform_code=stop['platform_code'], arrival_seconds=seconds(r['arrival_time']),
                     departure_seconds=seconds(r['departure_time']), stop_sequence=int(r['stop_sequence']))
            if r['arrival_seconds'] is None or r['departure_seconds'] is None:
                raise ValueError('Missing selected schedule times')
            rows.append(r)
    existing = list(read_csv(timetable))
    key = lambda r: (r['trip_id'], r['stop_id'], int(r['stop_sequence']), r['arrival_time'], r['departure_time'])
    endpoint_rows = [r for r in rows if r['station'] != 'Olten']
    if Counter(map(key, existing)) != Counter(map(key, endpoint_rows)):
        raise ValueError('Re-extracted target visits disagree with existing timetable')
    observations = defaultdict(list)
    raw_counts = Counter()
    selected_ist = []
    for line, r in enumerate(read_csv(ist, ';'), 2):
        raw_counts['all_rows'] += 1
        if r['BETRIEBSTAG'] != day.strftime('%d.%m.%Y'):
            raw_counts['other_service_date'] += 1
            continue
        station = resolve_station(r, aliases)
        if station not in target_roots:
            continue
        r.update(source_line=line, station_stop_id=station)
        selected_ist.append(r)
        observations[(r['FAHRT_BEZEICHNER'], station)].append(r)
    print('Matching historical events and evaluating transfer rules', flush=True)
    for row in rows:
        attach_observation(row, observations, day)
    # Reject any source event assigned to multiple GTFS visits, even if both
    # schedules agree. Keep those duplicates in the audit but never replay them.
    uses = Counter(r.get('ist_source_line') for r in rows if r['match_status'] == 'exact')
    for r in rows:
        if r['match_status'] == 'exact' and uses[r['ist_source_line']] > 1:
            r['match_status'] = 'reverse_ambiguous'
            r['arrival_real_seconds'] = r['departure_real_seconds'] = ''
    rules = defaultdict(list)
    rule_counts = Counter()
    target_rule_counts = Counter()
    for line, r in enumerate(read_csv(feed / 'transfers.txt'), 2):
        if r['from_stop_id'] in selected_stops and r['to_stop_id'] in selected_stops:
            r['source_line'] = line
            rules[(r['from_stop_id'], r['to_stop_id'])].append(r)
            rule_counts[r['transfer_type']] += 1
            if stops[roots[r['from_stop_id']]]['stop_name'] != 'Olten' and stops[roots[r['to_stop_id']]]['stop_name'] != 'Olten':
                target_rule_counts[r['transfer_type']] += 1
    candidates, exclusions = candidate_routes(rows, rules, active)
    used = {r.get('ist_source_line') for r in rows}
    unmatched = [r for r in selected_ist if r['source_line'] not in used]
    all_ids = {r['original_trip_id'] for r in trips.values()}
    for r in unmatched:
        r['unmatched_reason'] = ('journey_id_not_in_active_rail_trips' if r['FAHRT_BEZEICHNER'] not in all_ids
                                 else 'no_unique_scheduled_station_visit')
    def summarize(group):
        return {'rows': len(group), 'trips': len({r['trip_id'] for r in group}),
                'match_status': dict(Counter(r['match_status'] for r in group)),
                'identity_unique': sum(r['identity_candidates'] == 1 for r in group),
                'cancelled': sum(r.get('ist_FAELLT_AUS_TF') == 'true' for r in group),
                'arrival_REAL_usable': sum(r.get('arrival_real_seconds', '') != '' for r in group),
                'departure_REAL_usable': sum(r.get('departure_real_seconds', '') != '' for r in group),
                'arrival_status': dict(Counter(r.get('ist_AN_PROGNOSE_STATUS', 'NO_MATCH') for r in group)),
                'departure_status': dict(Counter(r.get('ist_AB_PROGNOSE_STATUS', 'NO_MATCH') for r in group)),
                'planned_arrival_present': sum(r.get('arrival_schedule_difference_seconds', '') != '' for r in group),
                'planned_arrival_equal': sum(r.get('arrival_schedule_difference_seconds', '') == 0 for r in group),
                'planned_departure_present': sum(r.get('departure_schedule_difference_seconds', '') != '' for r in group),
                'planned_departure_equal': sum(r.get('departure_schedule_difference_seconds', '') == 0 for r in group)}
    summary = {'service_date': date_key, 'feed_directory': str(feed), 'ist_file': str(ist),
               'stop_times_scanned': scanned, 'raw_ist': dict(raw_counts),
               'existing_timetable_reextraction_equal': True, 'active_services': len(active),
               'target_stations': summarize(endpoint_rows), 'all_three_stations': summarize(rows),
               'by_station': {name: summarize([r for r in rows if r['station'] == name]) for name in NAMES},
               'raw_ist_target_rows': sum(stops[r['station_stop_id']]['stop_name'] != 'Olten' for r in selected_ist),
               'unmatched_ist_by_station': dict(Counter(stops[r['station_stop_id']]['stop_name'] for r in unmatched)),
               'unmatched_ist_reasons': dict(Counter(r['unmatched_reason'] for r in unmatched)),
               'transfer_rows_target_stations_all_dates': dict(target_rule_counts),
               'transfer_rows_three_stations_all_dates': dict(rule_counts),
               'candidate_counts': dict(Counter(r['kind'] for r in candidates)),
               'route_replay_counts': dict(Counter(r['historical_route_status'] for r in candidates)),
               'transfer_replay_counts': dict(Counter(r['transfer_outcome'] for r in candidates if r['kind'] == 'one_transfer')),
               'candidate_exclusions': exclusions,
               'scope': 'Bern to Zürich HB, direct or via Olten, 06:00<=departure<22:00, <=180min journey, <=60min transfer; explicit active type-2 transfer rules only; schedule-first enumeration; REAL-only historical replay using planned platforms.'}
    write_csv(output / 'matched_station_events.csv', rows)
    write_csv(output / 'schedule_mismatches.csv', [r for r in rows if r['match_status'] != 'exact'])
    write_csv(output / 'unmatched_ist_events.csv', unmatched)
    write_csv(output / 'candidate_routes.csv', candidates)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date', default='20260917')
    p.add_argument('--feed', type=Path, default=ROOT / 'data/raw/gtfs/gtfs_fp2026_20260916')
    p.add_argument('--ist', type=Path, default=ROOT / 'data/raw/gtfs/istdaten/2026-09-17_istdaten.csv')
    p.add_argument('--timetable', type=Path, default=ROOT / 'data/processed/gtfs/scheduled_timetable_20260917.csv')
    p.add_argument('--trips', type=Path, default=ROOT / 'data/processed/gtfs/active_rail_trips_20260917.csv')
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/delay_linkage/20260917')
    args = p.parse_args()
    run(args.feed, args.ist, args.timetable, args.trips, args.output, datetime.strptime(args.date, '%Y%m%d'))


if __name__ == '__main__':
    main()
