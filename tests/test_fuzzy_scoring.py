import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.scoring.fuzzy.inference import Sugeno, partition, sensitivity_models
from src.scoring.fuzzy.ranking import CandidatePool, evidence, recommendation_rows, winning_explanations


class FuzzyScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_file = Path(__file__).resolve().parents[1] / "configs/fuzzy_model_v1.yaml"
        cls.config = yaml.safe_load(config_file.read_text())
        cls.model = Sugeno.from_config(cls.config)

    def test_shoulder_triangle_partition(self):
        result = partition([-2, 0, 2.5, 5, 10, 15, 50], (0, 5, 15))
        np.testing.assert_allclose(result, [[1, 0, 0], [1, 0, 0], [.5, .5, 0], [0, 1, 0],
                                            [0, .5, .5], [0, 0, 1], [0, 0, 1]])
        with self.assertRaises(ValueError):
            partition(np.nan, (0, 5, 15))
        with self.assertRaises(ValueError):
            partition(1, (0, 5, 5))

    def test_frozen_case_and_trace(self):
        model = self.model
        time, risk = model.memberships([0, 4], [0.012833229315852495, 0.0010901097160742933])
        scores = [model.scores(time, risk, value) for value in (0, .5, 1)]
        np.testing.assert_allclose(scores, [[94.777847123, 80], [86.944617807, 88], [79.111388491, 93.6]], atol=1e-8)
        np.testing.assert_array_equal(np.argmax(scores, axis=1), [0, 1, 1])
        weights, contributions = model.trace(time, risk, .375)
        np.testing.assert_allclose(weights.sum(axis=(1, 2, 3)), 1)
        np.testing.assert_allclose(contributions.sum(axis=(1, 2, 3)), model.scores(time, risk, .375))

    def test_crisp_ties_and_sensitivity_constraints(self):
        model = self.model
        self.assertEqual(float(model.scores(*model.memberships(2.5, .0125), .25, crisp=True)), 100)
        self.assertEqual(float(model.scores(*model.memberships(2.5, .0125), .251, crisp=True)), 100)
        self.assertEqual(float(model.scores(*model.memberships(2.501, .01251), .251, crisp=True)), 60)
        scenarios = list(sensitivity_models(model, self.config["sensitivity"]))
        self.assertEqual(sum(change["kind"] == "membership" for change, _ in scenarios), 10)
        for change, alternative in scenarios:
            if change["kind"] == "rule":
                difference = (alternative.rules - model.rules).ravel()
                self.assertEqual(np.count_nonzero(difference), 1)
                self.assertEqual(np.abs(difference).sum(), 5)
            self.assertTrue((np.diff(alternative.rules, axis=1) <= 0).all())
            self.assertTrue((np.diff(alternative.rules, axis=2) <= 0).all())

    def test_partial_coverage_missing_risk_and_ties(self):
        requests = pd.DataFrame({"request_id": ["partial", "fallback", "empty"],
                                 "service_date": "20261116", "request_time": "08:00"})
        data = [("partial", "no-risk", 16, np.nan, 0, False),
                ("partial", "a", 20, .004, 120, True),
                ("partial", "b", 20, .003, 120, True),
                ("partial", "z", 20, .003, 120, True),
                ("partial", "slow", 22, .003, 120, True),
                ("partial", "negative", 10, .002, -1, True),
                ("fallback", "c", 9, np.nan, 0, False),
                ("fallback", "a", 9, np.nan, 30, False),
                ("empty", "negative", 10, .002, -1, True)]
        candidates = pd.DataFrame(data, columns=["request_id", "route_id", "travel_time_minutes", "predicted_risk",
                                                 "planned_slack_seconds", "prediction_supported"])
        candidates["station"] = "Olten"
        candidates["transfer_id"] = "sample"
        pool = CandidatePool(candidates, requests, 1e-9)
        time, risk = pool.memberships(self.model)
        scores = self.model.scores(time, risk, .5)
        winners = pool.winners(scores)
        score_rows, active = evidence(pool, self.model, "balanced", .5, time, risk, scores, winners)
        picks = recommendation_rows(pool, winners, "F1_balanced", scores, winning_explanations(score_rows))
        self.assertListEqual(picks.coverage_status.tolist(), ["partial", "none", "no_candidates"])
        self.assertListEqual(picks.route_id.iloc[:2].tolist(), ["b", "a"])
        self.assertListEqual(picks.fallback_used.tolist(), [False, True, False])
        self.assertTrue(pd.isna(picks.route_id.iloc[2]))
        self.assertTrue(pd.isna(picks.suitability.iloc[1]))
        self.assertEqual(picks.additional_time_minutes.iloc[0], 4)
        self.assertEqual(picks.suitability.iloc[0], 88)
        self.assertIn("R13", picks.explanation.iloc[0])
        self.assertEqual(active.loc[active.route_id.eq("b"), "weighted_contribution"].sum(), 88)
        self.assertEqual(score_rows.loc[score_rows.route_id.eq("b"), "fuzzy_rank"].item(), 1)
