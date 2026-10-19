"""Test request fairness, schedule-only selection and boundary completeness."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.evaluation.decision_opportunity import (
    PLANNED_FIELDS, analyze_request, boundary_times, clock, load_routes,
)


def route(name, dep, arr, kind='direct'):
    return {'candidate_id': name, 'kind': kind, 'dep': dep, 'arr': arr,
            'transfers': int(kind == 'one_transfer'),
            'departure': clock(dep), 'arrival': clock(arr)}


class DecisionOpportunityTests(unittest.TestCase):
    def test_waiting_time_changes_fastest_choice(self):
        # Direct train has a shorter ride, but arrives later after waiting.
        routes = [route('direct', 30000, 32400), route('transfer', 28800, 32100, 'one_transfer')]
        result = analyze_request(routes, 28800, 3600, '20260917', 'test')
        self.assertEqual(result['baseline_kind'], 'one_transfer')
        self.assertEqual(result['direct_minus_transfer_seconds'], 300)
        self.assertEqual(result['pair_break_even_p_lambda_10'], 0.5)
        self.assertTrue(result['risk_penalty_can_change_direct_choice'])

    def test_all_candidates_share_request_time(self):
        routes = [route('a', 28800, 32000), route('b', 30000, 33000, 'one_transfer')]
        result = analyze_request(routes, 28800, 3600, '20260917', 'test')
        self.assertEqual(result['as_of_time'], '2026-09-17T07:50:00+02:00')
        self.assertEqual(result['candidate_count'], 2)

    def test_window_is_left_closed_right_open(self):
        routes = [route('start', 28800, 32000), route('end', 32400, 35000)]
        result = analyze_request(routes, 28800, 3600, '20260917', 'test')
        self.assertEqual(result['candidate_count'], 1)
        self.assertEqual(result['best_direct_candidate_id'], 'start')

    def test_direct_tie_break_is_fixed_without_risk(self):
        routes = [route('transfer', 28800, 32400, 'one_transfer'), route('direct', 30000, 32400)]
        result = analyze_request(routes, 28800, 3600, '20260917', 'test')
        self.assertEqual(result['comparison'], 'arrival_tie')
        self.assertEqual(result['baseline_kind'], 'direct')
        self.assertFalse(result['risk_penalty_can_change_direct_choice'])

    def test_boundary_representatives_cover_every_integer_second_state(self):
        routes = [route(str(t), t, t + 40) for t in (100, 140, 210, 260, 350)]
        def state(t):
            return tuple(r['candidate_id'] for r in routes if t <= r['dep'] < t + 60)
        all_states = {state(t) for t in range(100, 301)}
        boundary_states = {state(t) for t in boundary_times(routes, 100, 300, 60)}
        self.assertEqual(all_states, boundary_states)

    def test_retrospective_cancellation_does_not_remove_a_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'candidates.csv'
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(PLANNED_FIELDS) + ['historical_route_status'])
                writer.writeheader()
                writer.writerow(dict(kind='direct', origin='Bern', destination='Zürich HB',
                                     departure='08:00:00', arrival='09:00:00', duration_seconds='3600',
                                     first_trip_id='a', second_trip_id='', historical_route_status='disrupted'))
            routes = load_routes(path)
            self.assertEqual(len(routes), 1)
            self.assertNotIn('historical_route_status', routes[0])


if __name__ == '__main__':
    unittest.main()
