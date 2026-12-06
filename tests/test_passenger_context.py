import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.context.context_fuzzy import contextual_suitability
from src.context.context_numeric import contextual_cost
from src.context.evaluation import attach_outcomes, metrics, responsiveness
from src.context.membership_functions import comfort_terms
from src.context.passenger_profiles import PassengerProfile
from src.context.ranking import ContextRanker
from src.context.run_experiment import case_replay, settings

ROOT = Path(__file__).resolve().parents[1]


class PassengerContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.numeric, cls.fuzzy, cls.profiles = settings(ROOT / "configs/passenger_context_v1.yaml")

    def ranker(self, routes, request_ids=("r",)):
        table = pd.DataFrame(routes).assign(request_id="r", station="Bern")
        table["transfer_id"] = table.route_id
        requests = pd.DataFrame({"request_id": request_ids}).assign(service_date="20261116", request_time="08:00")
        return ContextRanker(table, requests, self.numeric, self.fuzzy)

    def test_comfort_partition_and_equal_thresholds(self):
        slack = np.array([2.999, 3, 6, 10, 12.0])
        insufficient, tight, comfortable = comfort_terms(slack, self.profiles["P2"])
        np.testing.assert_allclose(insufficient, [1, 0, 0, 0, 0])
        np.testing.assert_allclose(tight, [0, 1, 4 / 7, 0, 0])
        np.testing.assert_allclose(comfortable, [0, 0, 3 / 7, 1, 1])
        np.testing.assert_allclose(insufficient + tight + comfortable, 1)
        same_threshold = PassengerProfile("Equal thresholds", 3, 3, None)
        np.testing.assert_allclose(comfort_terms(slack, same_threshold)[2], [0, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            PassengerProfile("Invalid", 3, 2, None)
        with self.assertRaises(ValueError):
            PassengerProfile("Invalid", 3, 3, -1)

    def test_context_formulas_and_ablation(self):
        np.testing.assert_allclose(contextual_cost([125, 128], [3 / 7, 1.0], 10), [125 + 40 / 7, 128])
        np.testing.assert_allclose(contextual_suitability([87, 88], [3 / 7, 1.0], .2), [69.6 + 60 / 7, 90.4])
        with self.assertRaises(ValueError):
            contextual_cost([125], [0], -1)
        with self.assertRaises(ValueError):
            contextual_suitability([100], [1], 1.1)

    def test_frozen_bern_olten_case(self):
        source = json.loads((ROOT / "results/numeric_scoring/route_case_results.json").read_text())
        result = case_replay(source, self.config, self.numeric, self.fuzzy, self.profiles)
        self.assertTrue(all(result["checks"].values()))
        p2 = next(row for row in result["replays"] if row["scenario"] == "P2" and row["preference"] == "balanced")
        a, b = p2["routes"]
        self.assertAlmostEqual(a["f1_suitability"], 86.9446178069125)
        self.assertAlmostEqual(b["f1_suitability"], 88)
        self.assertEqual((a["predicted_risk"], b["predicted_risk"]),
                         tuple(route["predicted_risk"] for route in source["routes"]))
        self.assertEqual((a["personal_slack_minutes"], b["personal_slack_minutes"]), (3, 25))
        self.assertAlmostEqual(a["n2_cost_minutes"], 130.56425450904146)
        self.assertAlmostEqual(a["f2_crisp_suitability"], .8 * a["f1_suitability"])
        self.assertEqual(p2["recommendations"]["N2"], "B")
        self.assertEqual(p2["recommendations"]["F2"], "B")

    def test_fallback_respects_constraints_and_b0_anchor_is_fixed(self):
        ranker = self.ranker([
            dict(route_id="fast", travel_time_minutes=100, planned_slack_seconds=60,
                 predicted_risk=.02, prediction_supported=True),
            dict(route_id="slow", travel_time_minutes=104, planned_slack_seconds=360,
                 predicted_risk=np.nan, prediction_supported=False),
            dict(route_id="negative", travel_time_minutes=90, planned_slack_seconds=-1,
                 predicted_risk=np.nan, prediction_supported=False),
        ], request_ids=("r", "empty"))
        self.assertEqual(ranker.pool.table.route_id[ranker.pool.b0[0]], "fast")
        profile = PassengerProfile("Boundary", 3, 6, 4)
        attributes = ranker.audit_scenario(profile)
        scores, picks = ranker.extend(attributes, profile, "balanced", 10, .2)
        for model in picks:
            rows = ranker.recommendation_rows(picks[model], scores[model], attributes, profile, model)
            self.assertEqual(rows.route_id.iloc[0], "slow")
            self.assertEqual(rows.additional_time_minutes.iloc[0], 4)
            self.assertEqual(rows.selection_status.to_list(), ["fastest_eligible_fallback", "no_context_eligible_route"])
        too_tight = PassengerProfile("Narrow", 3, 6, 3.999)
        _, picks = ranker.extend(ranker.context(too_tight), too_tight, "balanced", 10, .2)
        for choice in picks.values():
            np.testing.assert_array_equal(choice, [-1, -1])

    def test_pareto_keeps_a_slower_option_with_higher_comfort(self):
        ranker = self.ranker([
            dict(route_id=route, travel_time_minutes=time, planned_slack_seconds=slack,
                 predicted_risk=risk, prediction_supported=True)
            for route, time, slack, risk in (("fast", 100, 240, .01), ("comfortable", 105, 600, .02),
                                             ("dominated", 106, 600, .03))
        ])
        attributes = ranker.audit_scenario(self.profiles["P2"])
        self.assertEqual(attributes.pareto_dominated_3d.to_list(), [False, False, True])

    def test_original_tie_order_is_preserved(self):
        numeric = dict(self.numeric, preference_profiles=dict(self.numeric["preference_profiles"], balanced=0))
        table = pd.DataFrame({
            "route_id": ["a", "b"], "transfer_id": ["a", "b"], "travel_time_minutes": [100, 100],
            "planned_slack_seconds": [300, 300], "predicted_risk": [.004, .003],
            "prediction_supported": [True, True],
        }).assign(request_id="r", station="Bern")
        requests = pd.DataFrame({"request_id": ["r"], "service_date": ["20261116"], "request_time": ["08:00"]})
        ranker = ContextRanker(table, requests, numeric, self.fuzzy)
        expected = {"N1": "a", "F1": "b"}
        for model, route in expected.items():
            self.assertEqual(ranker.pool.table.route_id[ranker.base_picks["balanced"][model][0]], route)

    def test_evaluation_denominators_and_inclusive_history_boundary(self):
        rows = pd.DataFrame({
            "route_id": ["a", "b", "c", "d", "e", None], "transfer_id": list("abcde") + [None],
            "meets_minimum": [True, False, True, True, True, False],
            "within_time_budget": [True, True, False, True, True, False],
            "membership_comfortable": [.5, 0, .4, 1, 1, np.nan],
            "additional_time_minutes": [0, 0, 6, 1, 1, np.nan],
            "predicted_risk": [.01, .01, .01, .01, .01, np.nan],
        })
        history = pd.DataFrame({
            "observed_label": ["feasible", "feasible", "cancelled", "unknown", "not_stopping"],
            "realized_slack_seconds": pd.array([180, 179, None, None, None], dtype="Int64"),
        })
        evaluated = attach_outcomes(rows, history, np.array([0, 1, 2, 3, 4, -1]), self.profiles["P2"])
        self.assertEqual(evaluated.personal_feasibility_proxy.iloc[:2].to_list(), [True, False])
        self.assertTrue(evaluated.personal_feasibility_proxy.iloc[2:].isna().all())
        summary = metrics(evaluated)
        self.assertEqual(summary["personal_requirement_satisfaction"], 4 / 6)
        self.assertEqual(summary["recommendation_coverage"], 5 / 6)
        self.assertEqual(summary["personal_feasibility_proxy_rate"], 1 / 2)
        self.assertEqual(summary["combined_personal_feasibility_proxy_rate"], 1 / 4)
        self.assertEqual(summary["cancellation_exposure_rate"], 1 / 4)
        self.assertEqual(summary["time_budget_violation_rate"], 1 / 5)
        self.assertEqual(summary["low_comfort_rate"], 2 / 5)

    def test_route_change_and_availability_change_are_distinct(self):
        change = responsiveness(np.array([1, 2, 3, -1, -1]), np.array([1, 1, -1, 4, -1]))
        self.assertEqual(change["n_both_recommended"], 2)
        self.assertEqual(change["n_route_switches"], 1)
        self.assertEqual(change["n_lost_recommendation"], 1)
        self.assertEqual(change["n_gained_recommendation"], 1)
        self.assertEqual(change["any_change_rate"], 3 / 5)


if __name__ == "__main__":
    unittest.main()
