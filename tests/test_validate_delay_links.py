"""Boundary tests for historical matching and transfer feasibility."""

import unittest
from datetime import datetime

from src.data.validate_delay_links import (
    attach_observation, candidate_routes, ist_seconds, resolve_station, seconds,
    transfer_outcome, transfer_rule,
)


DAY = datetime(2026, 9, 17)


def scheduled(**changes):
    row = dict(trip_id='a', original_trip_id='journey-a', station_stop_id='parent',
               stop_id='platform-a', route_id='route-a', arrival_seconds=90000,
               departure_seconds=90060)
    row.update(changes)
    return row


def observed(**changes):
    row = dict(ANKUNFTSZEIT='18.09.2026 01:00', ABFAHRTSZEIT='18.09.2026 01:01',
               AN_PROGNOSE='18.09.2026 01:03:20', AB_PROGNOSE='18.09.2026 01:04:00',
               AN_PROGNOSE_STATUS='REAL', AB_PROGNOSE_STATUS='REAL',
               FAELLT_AUS_TF='false', DURCHFAHRT_TF='false', source_line=3)
    row.update(changes)
    return row


def rule(**changes):
    row = dict(from_trip_id='', to_trip_id='', from_route_id='', to_route_id='',
               transfer_type='2', min_transfer_time='300', service_id='', source_line=2)
    row.update(changes)
    return row


class DelayLinkTests(unittest.TestCase):
    def test_midnight_offsets_are_not_wrapped(self):
        self.assertEqual(seconds('25:00:00'), 90000)
        self.assertEqual(ist_seconds('18.09.2026 01:03:20', DAY), 90200)
        linked = attach_observation(scheduled(), {('journey-a', 'parent'): [observed()]}, DAY)
        self.assertEqual(linked['match_status'], 'exact')
        self.assertEqual(linked['arrival_ist_delay_seconds'], 200)

    def test_day_mismatch_is_quarantined(self):
        obs = observed(ANKUNFTSZEIT='17.09.2026 01:00')
        linked = attach_observation(scheduled(), {('journey-a', 'parent'): [obs]}, DAY)
        self.assertEqual(linked['match_status'], 'schedule_mismatch')
        self.assertEqual(linked['arrival_schedule_difference_seconds'], -86400)
        self.assertEqual(linked['departure_real_seconds'], '')

    def test_forecast_and_cancellation_are_not_actual_zero_delay(self):
        for changes in [dict(AN_PROGNOSE_STATUS='PROGNOSE'), dict(FAELLT_AUS_TF='true'),
                        dict(DURCHFAHRT_TF='true'), dict(AN_PROGNOSE='')]:
            with self.subTest(changes=changes):
                linked = attach_observation(scheduled(), {('journey-a', 'parent'): [observed(**changes)]}, DAY)
                self.assertEqual(linked['arrival_real_seconds'], '')

    def test_duplicates_remain_ambiguous(self):
        linked = attach_observation(scheduled(), {('journey-a', 'parent'): [observed(), observed()]}, DAY)
        self.assertEqual(linked['match_status'], 'ambiguous')
        self.assertNotIn('arrival_real_seconds', linked)

    def test_repeated_visits_disambiguated_by_planned_time(self):
        other = observed(ANKUNFTSZEIT='18.09.2026 02:00', ABFAHRTSZEIT='18.09.2026 02:01')
        linked = attach_observation(scheduled(), {('journey-a', 'parent'): [other, observed()]}, DAY)
        self.assertEqual(linked['match_status'], 'exact')
        self.assertEqual(linked['identity_candidates'], 2)

    def test_station_id_conflict_is_rejected(self):
        aliases = {'station-sloid': {'parent'}, '8500000': {'other'}}
        self.assertIsNone(resolve_station({'SLOID': 'station-sloid', 'BPUIC': '8500000'}, aliases))
        self.assertEqual(resolve_station({'SLOID': '', 'BPUIC': '850000012'}, aliases), 'other')

    def test_both_train_delays_determine_transfer(self):
        incoming = scheduled(arrival_seconds=28800, arrival_real_seconds=29220)
        outgoing = scheduled(departure_seconds=29400, departure_real_seconds=29520)
        outcome = transfer_outcome(incoming, outgoing, 300)
        self.assertEqual(outcome['planned_slack_seconds'], 300)
        self.assertEqual(outcome['replay_slack_seconds'], 0)
        self.assertEqual(outcome['transfer_outcome'], 'feasible')
        outgoing['departure_real_seconds'] -= 1
        self.assertEqual(transfer_outcome(incoming, outgoing, 300)['transfer_outcome'], 'insufficient_time')

    def test_cancellation_overrides_missing_timestamps(self):
        incoming = scheduled(match_status='exact', ist_FAELLT_AUS_TF='true')
        outgoing = scheduled()
        self.assertEqual(transfer_outcome(incoming, outgoing, 300)['transfer_outcome'], 'cancelled')
        incoming['ist_FAELLT_AUS_TF'] = 'false'
        self.assertEqual(transfer_outcome(incoming, outgoing, 300)['transfer_outcome'], 'unknown')

    def test_specific_active_rule_overrides_parent_rule(self):
        incoming, outgoing = scheduled(), scheduled(trip_id='b', stop_id='platform-b')
        rules = {('parent', 'parent'): [rule()],
                 ('platform-a', 'platform-b'): [rule(from_trip_id='a', to_trip_id='b',
                                                        min_transfer_time='60', service_id='special')]}
        chosen, _ = transfer_rule(incoming, outgoing, rules, set())
        self.assertEqual(chosen['min_transfer_time'], '300')
        chosen, _ = transfer_rule(incoming, outgoing, rules, {'special'})
        self.assertEqual(chosen['min_transfer_time'], '60')

    def test_conflicts_prohibited_and_in_seat_are_not_normal_transfers(self):
        incoming, outgoing = scheduled(), scheduled(stop_id='platform-b')
        rules = {('platform-a', 'platform-b'): [rule(), rule(min_transfer_time='600')]}
        self.assertEqual(transfer_rule(incoming, outgoing, rules, set()), (None, 'conflicting_rules'))
        for kind in ('1', '3', '4', '5'):
            rules[('platform-a', 'platform-b')] = [rule(transfer_type=kind)]
            self.assertEqual(transfer_rule(incoming, outgoing, rules, set()), (None, 'type_' + kind))

    def test_route_generation_uses_schedule_not_future_observations(self):
        def visit(trip, name, seq, minute):
            return dict(trip_id=trip, original_trip_id='journey-' + trip,
                        trip_short_name=trip, route_id=trip, station=name,
                        stop_sequence=seq, stop_id=name + '-' + trip,
                        station_stop_id=name, platform_code='',
                        arrival_seconds=minute * 60, departure_seconds=minute * 60,
                        arrival_time='%02d:%02d:00' % divmod(minute, 60),
                        departure_time='%02d:%02d:00' % divmod(minute, 60),
                        pickup_type='0', drop_off_type='0')
        a, b = visit('a', 'Bern', 1, 480), visit('a', 'Olten', 2, 510)
        c, d = visit('b', 'Olten', 1, 515), visit('b', 'Zürich HB', 2, 550)
        rules = {('Olten', 'Olten'): [rule()]}
        rows, _ = candidate_routes([a, b, c, d], rules, set())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['transfer_outcome'], 'unknown')
        self.assertEqual(rows[0]['historical_route_status'], 'unknown')
        b.update(match_status='exact', ist_FAELLT_AUS_TF='true')
        rows, _ = candidate_routes([a, b, c, d], rules, set())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['historical_route_status'], 'disrupted')
        a['pickup_type'] = '1'
        rows, _ = candidate_routes([a, b, c, d], rules, set())
        self.assertEqual(rows, [])


if __name__ == '__main__':
    unittest.main()
