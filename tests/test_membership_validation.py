import unittest

import pandas as pd
import numpy as np
from types import SimpleNamespace
from experiments.membership_validation.anchor_recommendation_sensitivity import paired_changes
from experiments.membership_validation.anchor_preference_consistency import transition_rows
from experiments.membership_validation.joint_anchor_sensitivity import joint_metrics
from src.scoring.fuzzy.inference import partition

from experiments.membership_validation.validate_membership import check_partition, distribution
from experiments.membership_validation.time_anchor_sensitivity import request_saturation
from experiments.membership_validation.risk_anchor_sensitivity import collision_summary


class MembershipValidationTest(unittest.TestCase):
    def test_breakpoints_and_distinct_shoulder_collisions(self):
        frame = pd.DataFrame({"request_id": ["a"] * 5 + ["b"] * 2,
                              "risk": [.005, .02, .03, .05, .08, .08, .08]})
        _, stats = distribution(frame, "risk", 100, (.5, 2, 5), ("Low", "Medium", "High"), 8, True)
        self.assertEqual([stats[f"band_{index}_count"] for index in range(1, 5)], [1, 1, 1, 4])
        self.assertEqual(stats["comparable_requests"], 1)
        self.assertEqual(stats["upper_collision_requests"], 1)
        self.assertEqual(stats["coverage"], 7 / 8)

    def test_frozen_partitions(self):
        self.assertTrue(all(check_partition((0, 5, 15), 180).values()))
        self.assertTrue(all(check_partition((.5, 2, 5), 100).values()))

    def test_request_saturation_uses_distinct_times_and_includes_zero_counts(self):
        points = pd.DataFrame({"request_id": ["a", "a", "b", "b", "c"],
                               "additional_time_minutes": [15, 35, 20, 20, 0]})
        stats = request_saturation(points, ["a", "b", "c"], 15)
        self.assertEqual(stats["affected_requests"], 1)
        self.assertEqual(stats["affected_rate"], 1 / 3)
        self.assertEqual(stats["mean_saturated_points_per_request"], 4 / 3)
        self.assertEqual(stats["mean_spread_affected_minutes"], 20)

    def test_risk_collision_requires_distinct_risk_within_one_request(self):
        points = pd.DataFrame({"request_id": ["a", "a", "b", "b"], "risk": [.1, .3, .2, .2]})
        affected, rate, spread, _ = collision_summary(
            points, partition(points.risk, (.5, 2, 5)), "risk", 2)
        self.assertEqual((affected, rate), (1, .5))
        self.assertAlmostEqual(spread, .2)

    def test_joint_collision_is_counted_only_within_a_request(self):
        points = pd.DataFrame({"request_id": ["a", "a", "b", "c"]})
        vectors = [[0, 1], [0, 1], [0, 1], [0, 1]]
        self.assertEqual(joint_metrics(points, vectors, 3), (1, 1 / 3, 2, .5))

    def test_top1_deltas_use_percentage_points_and_changed_subset(self):
        pool = SimpleNamespace(
            table=pd.DataFrame({"travel_time_minutes": [90, 100, 80],
                                "prediction_supported": [True, True, True],
                                "predicted_risk": [.02, .01, .03]}),
            pareto=pd.array([False, False, False], dtype="boolean"),
        )
        stats = paired_changes(pool, np.array([0, 2]), np.array([1, 2]))
        self.assertEqual(stats["fraction_changed"], .5)
        self.assertEqual(stats["mean_time_delta_minutes"], 5)
        self.assertAlmostEqual(stats["mean_changed_risk_delta_pp"], -1)

    def test_preference_transition_does_not_use_unsupported_risk(self):
        pool = SimpleNamespace(
            requests=pd.DataFrame({"request_id": ["a", "b"]}),
            table=pd.DataFrame({"route_id": ["fast", "slow"], "travel_time_minutes": [90, 95],
                                "prediction_supported": [True, False], "predicted_risk": [.02, .01]}),
        )
        rows = transition_rows(pool, np.array([0, -1]), np.array([1, 0]))
        self.assertEqual(rows.request_id.tolist(), ["a"])
        self.assertEqual(rows.time_delta_minutes.tolist(), [5])
        self.assertTrue(rows.risk_delta_pp.isna().all())
