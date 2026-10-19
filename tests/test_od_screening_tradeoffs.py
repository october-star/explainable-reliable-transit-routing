"""Regression checks against the frozen 20260917 OD-screening artifacts."""

from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import tempfile
import unittest

from src.evaluation.export_od_screening_tradeoffs import ROOT, export, rows, sha256
from src.evaluation.extract_transfer_tradeoffs import (
    annotate_pair, candidate_pairs, enrich_pair, load_routes, non_dominated,
    parse_date, plan_request_times, replay,
)

SCREEN = ROOT / "outputs/od_screening/20260917"
RESULT = ROOT / "outputs/transfer_tradeoff_examples/20260917"
ORIGIN_ID = "Parentch:1:sloid:4300"


@unittest.skipUnless((SCREEN / "manifest.json").exists(), "Frozen OD-screening artifacts unavailable")
class FrozenTradeoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = [r for r in rows(SCREEN / "scheduled_candidates.csv")
                        if r["origin"] == "Biel/Bienne"]
        cls.metrics = [r for r in rows(SCREEN / "request_metrics.csv")
                       if r["origin_id"] == ORIGIN_ID and r["mode"] == "grid"
                       and r["window_minutes"] == "60"]
        cls.normalized = rows(RESULT / "normalized_candidates.csv")
        cls.routes, cls.excluded = load_routes(
            RESULT / "normalized_candidates.csv", {}, "Biel/Bienne", "Luzern",
            parse_date("20260917"), 180, 60)

    def test_frozen_candidate_count_and_complete_gtfs_identity(self):
        summary = json.loads((SCREEN / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["ods"]["Biel/Bienne"]["scheduled_candidates"], 304)
        self.assertEqual(len(self.original), len(self.normalized))
        self.assertEqual(len(self.normalized), 304)
        self.assertEqual(self.excluded, {})
        self.assertEqual({r["candidate_id"] for r in self.original},
                         {r["route_id"] for r in self.normalized})
        original_by_id = {r["candidate_id"]: r for r in self.original}
        for row in self.normalized:
            source = original_by_id[row["route_id"]]
            self.assertEqual(row["from_trip_id"], source["first_trip_id"])
            self.assertEqual(row["to_trip_id"], source["second_trip_id"])
            self.assertEqual(row["transfer_station_id"], source["via_station_id"])
            self.assertEqual(row["transfer_rule_type"], "2")
            self.assertEqual(row["transfer_rule_source_line"], source["transfer_rule_source_line"])
            self.assertEqual(row["planned_slack_seconds"], source["planned_slack_seconds"])
            self.assertEqual(len(json.loads(row["gtfs_required_event_keys"])), 4)

    def test_export_is_deterministic_and_preserves_original_report(self):
        manifest = json.loads((SCREEN / "manifest.json").read_text(encoding="utf-8"))
        recorded = {Path(x["path"]).name: x["sha256"] for x in manifest["outputs"]}
        self.assertEqual(sha256(SCREEN / "report_zh.md"), recorded["report_zh.md"])
        self.assertEqual(sha256(SCREEN / "scheduled_candidates.csv"), recorded["scheduled_candidates.csv"])
        with tempfile.TemporaryDirectory() as folder:
            generated = Path(folder) / "normalized.csv"
            audit = export(SCREEN, generated)
            self.assertEqual(audit["scheduled_candidate_rows"], 304)
            self.assertFalse(audit["history_used_for_candidate_selection"])
            self.assertEqual(generated.read_bytes(), (RESULT / "normalized_candidates.csv").read_bytes())

    def test_901_requests_and_all_schedule_tradeoff_pairs(self):
        original_summary = json.loads((SCREEN / "summary.json").read_text(encoding="utf-8"))["ods"]["Biel/Bienne"]
        self.assertEqual(original_summary["primary_requests"], 901)
        self.assertEqual(original_summary["tradeoff_requests"], 901)
        self.assertEqual(len(self.metrics), 901)
        self.assertEqual(sum(r["structural_tradeoff"] == "True" for r in self.metrics), 901)
        requests = plan_request_times(parse_date("20260917"), "06:00:00", "22:00:00", 60, 60)
        self.assertEqual(len(requests), 901)
        metric_by_time = {r["earliest_departure"]: r for r in self.metrics}
        memberships = defaultdict(set)
        for r in rows(SCREEN / "frontier_memberships.csv"):
            if r["origin_id"] == ORIGIN_ID and r["mode"] == "grid" and r["window_minutes"] == "60":
                memberships[r["request_key"]].add(r["candidate_id"])
        total_pairs, unique_pairs = 0, set()
        for request in requests:
            clock = request.strftime("%H:%M:%S")
            metric = metric_by_time[clock]
            feasible = [r for r in self.routes
                        if request <= r.departure < request + timedelta(minutes=60)]
            frontier = non_dominated(feasible, request)
            self.assertEqual(len(feasible), int(metric["candidate_count"]))
            self.assertEqual({r.route_id for r in frontier}, memberships[metric["request_key"]])
            pairs = candidate_pairs(frontier)
            self.assertTrue(pairs)
            for a, b in pairs:
                self.assertLess(a.arrival, b.arrival)
                self.assertLess(a.slack_seconds, b.slack_seconds)
                unique_pairs.add((a.route_id, b.route_id))
            total_pairs += len(pairs)
        self.assertEqual(total_pairs, 8382)
        self.assertEqual(len(unique_pairs), 503)
        extracted = json.loads((RESULT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(extracted["candidate_rows_used"], 304)
        self.assertEqual(extracted["request_count"], 901)
        self.assertEqual(extracted["requests_with_planned_time_slack_tradeoff"], 901)
        self.assertEqual(extracted["tradeoff_pairs_in_full_request_grid_after_thresholds"], total_pairs)
        self.assertEqual(extracted["unique_route_pairs_after_thresholds"], len(unique_pairs))

    def test_replay_matches_validated_REAL_only_outcome(self):
        by_id = {r["route_id"]: r for r in self.normalized}
        mapping = {"feasible": "timing_feasible", "insufficient_time": "insufficient_time",
                   "cancelled": "cancelled", "not_stopping": "not_stopping", "unknown": "missing_REAL"}
        counts = Counter()
        for route in self.routes:
            raw = by_id[route.route_id]
            label, reason, slack, _ = replay(route)
            self.assertEqual(reason, mapping[raw["validated_transfer_outcome"]])
            if raw["validated_transfer_outcome"] in {"feasible", "insufficient_time"}:
                self.assertEqual(slack, raw["validated_replay_slack_seconds"])
                self.assertEqual(label, "0" if reason == "timing_feasible" else "1")
            elif reason == "cancelled":
                self.assertEqual(label, "1")
            else:
                self.assertEqual(label, "UNKNOWN")
            counts[reason] += 1
        self.assertEqual(counts, {"timing_feasible": 270, "cancelled": 24,
                                  "insufficient_time": 5, "missing_REAL": 5})

    def test_selected_examples_are_planned_first_and_at_most_three(self):
        examples = rows(RESULT / "representative_pairs.csv")
        self.assertLessEqual(len(examples), 3)
        self.assertEqual(len(examples), 3)
        by_id = {r.route_id: r for r in self.routes}
        for row in examples:
            a, b = by_id[row["a_id"]], by_id[row["b_id"]]
            self.assertLess(a.arrival, b.arrival)
            self.assertLess(a.slack_seconds, b.slack_seconds)
            self.assertEqual(row["a_historical_reason"], replay(a)[1])
            self.assertEqual(row["b_historical_reason"], replay(b)[1])
            # Changing historical fields cannot change either plan-only pair.
            planned = enrich_pair(a.departure, a, b, 10)
            altered = dict(planned)
            a.raw["cancelled"] = "true"
            a.raw["disruption_confirmed"] = "true"
            self.assertEqual(candidate_pairs([a, b]), [(a, b)])
            self.assertEqual(enrich_pair(a.departure, a, b, 10), altered)
            self.assertEqual(annotate_pair(planned, by_id)["a_historical_reason"], "cancelled")
            # Restore in-memory data for other examples.
            a.raw["cancelled"] = "false"
            a.raw["disruption_confirmed"] = "false"


if __name__ == "__main__":
    unittest.main()
