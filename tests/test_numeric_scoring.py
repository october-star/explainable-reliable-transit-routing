import unittest

import pandas as pd

from src.routing.candidate_routes import request_pools
from src.scoring.numeric_model import score_request, sensitivity_choices
from src.scoring.pareto import dominated_routes


def route(identifier, time, slack, risk):
    return {"route_id": identifier, "travel_time_minutes": time, "planned_slack_seconds": slack,
            "predicted_risk": risk, "prediction_supported": risk is not None}


class NumericScoringTests(unittest.TestCase):
    def setUp(self):
        self.profiles = {"time_first": 1, "balanced": 3, "reliability_first": 5}
        self.a = route("A", 121, 360, 0.012833229315852495)
        self.b = route("B", 125, 1680, 0.0010901097160742933)

    def test_break_even_and_case_picks_use_percentage_points(self):
        picks, _, flags, coverage = score_request([self.b, self.a], self.profiles, 1e-9)
        self.assertEqual([pick["route"]["route_id"] for pick in picks], ["A", "B", "A", "A", "B"])
        self.assertEqual(flags, {"A": False, "B": False})
        self.assertEqual(coverage, "full")
        threshold = 4 / (100 * (self.a["predicted_risk"] - self.b["predicted_risk"]))
        best = sensitivity_choices([self.b, self.a], [threshold, threshold + 1e-4], 1e-9)
        self.assertEqual([r["route_id"] for r in best], ["A", "B"])

    def test_partial_and_no_risk_never_score_unknown_as_zero(self):
        unknown = route("unknown", 100, 600, None)
        impossible = route("invalid", 90, -1, 0.0)
        picks, scores, _, coverage = score_request([unknown, impossible, self.a], self.profiles, 1e-9)
        self.assertEqual(coverage, "partial")
        self.assertEqual(picks[0]["route"]["route_id"], "unknown")
        self.assertEqual(picks[2]["route"]["route_id"], "A")
        self.assertTrue(all(s["numeric_cost"] is None for s in scores if s["route_id"] != "A"))
        picks, _, _, coverage = score_request([unknown, impossible], self.profiles, 1e-9)
        self.assertEqual(coverage, "none")
        self.assertTrue(all(p["fallback_used"] and p["numeric_cost"] is None for p in picks[2:]))
        self.assertTrue(all(p["route"]["route_id"] == "unknown" for p in picks))

    def test_equal_pareto_points_do_not_dominate_each_other(self):
        copy = dict(self.a, route_id="C")
        slower = dict(self.a, route_id="D", travel_time_minutes=130)
        self.assertEqual(dominated_routes([self.a, copy, slower]), {"A": False, "C": False, "D": True})

    def test_request_time_includes_wait_and_window_excludes_upper_boundary(self):
        schedule = pd.DataFrame({
            "service_date": ["20261116"] * 2, "route_id": ["first", "boundary"],
            "departure_seconds": [22200, 25200], "arrival_seconds": [28200, 30000],
        })
        requests, candidates = request_pools(schedule, {
            "start": "06:00:00", "end_inclusive": "06:00:00", "step_seconds": 60, "departure_window_seconds": 3600,
        })
        self.assertEqual(requests.candidate_count.tolist(), [1])
        self.assertEqual(candidates.route_id.tolist(), ["first"])
        self.assertEqual(candidates.initial_wait_seconds.tolist(), [600])
        self.assertEqual(candidates.travel_time_minutes.tolist(), [110.0])
