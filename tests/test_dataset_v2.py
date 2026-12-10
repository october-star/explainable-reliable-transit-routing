import numpy as np
import pandas as pd

from src.generalization.dataset_v2_metrics import annotate_requests, predict_events
from src.generalization.dataset_v2_replay import read_config, replay_plan, CONFIG
from src.evaluation.build_historical_transfer_window import group_dates


def test_support_reasons_and_risk_are_recorded_for_each_planned_event():
    events = pd.DataFrame({"station": ["Bern", "Bern", "Olten", "Olten", "Aarau"],
                           "planned_slack_seconds": [359, 360, 3060, 3061, 600]})
    model = {"selected_model": {"kind": "constant", "risk": 0.02}, "selected_variant": "M2b",
             "support_seconds": {"Bern": [360, 3240], "Olten": [60, 3060]}, "version": "timing-shortfall-v1"}
    result = predict_events(events, model)
    assert result.prediction_supported.tolist() == [False, True, True, False, False]
    assert result.predicted_risk.isna().tolist() == [True, False, False, True, True]
    assert result.prediction_support_reason.tolist() == [
        "below_training_slack_minimum", "supported", "supported", "above_training_slack_maximum",
        "station_outside_training_support",
    ]


def test_exclusion_cost_is_null_when_there_is_no_supported_candidate():
    requests = pd.DataFrame({"request_id": ["a", "b", "c", "d"], "candidate_count": [2, 1, 0, 2]})
    routes = pd.DataFrame([
        ("a", "A", 6000, False), ("a", "B", 6180, True), ("b", "C", 6060, False),
        ("d", "D", 6060, False), ("d", "E", 6060, True),
    ], columns=["request_id", "route_id", "travel_time_seconds", "prediction_supported"])
    actual = annotate_requests(requests, routes)
    assert actual.coverage_status.tolist() == ["partial", "none", "no_candidates", "partial"]
    assert actual.fastest_prediction_supported.eq(False).fillna(False).tolist() == [True, True, False, True]
    np.testing.assert_allclose(actual.exclusion_time_cost_minutes, [3.0, np.nan, np.nan, 0.0], equal_nan=True)


def test_december_sixth_reuses_the_latest_prepublication_gtfs():
    grouped = group_dates(replay_plan(read_config(CONFIG)))
    assert sum(map(len, grouped.values())) == 21
    latest = max(day for days in grouped.values() for day in days)
    assert latest.isoformat() == "2026-12-06"
    assert latest in grouped["20261202"] and "20261205" not in grouped
