import numpy as np
import pandas as pd

from src.generalization.od_screening import audit_requests, choose_ods, pair_members


def test_tradeoff_rejects_dominated_routes_and_small_differences():
    arrivals = np.array([0, 120, 130, 180])
    risks = np.array([0.02, 0.018, 0.019, 0.0179])
    assert pair_members(arrivals, risks, 60, 0.001).tolist() == [0, 1, 3]
    assert pair_members(arrivals, risks, 60, 0.003).tolist() == []


def test_a_faster_direct_removes_a_transfer_pair_and_empty_dates_remain():
    routes = pd.DataFrame([
        {"service_date": "20261120", "station": "Bern", "prediction_supported": True,
         "departure_seconds": 21900, "arrival_seconds": 25200, "predicted_risk": 0.04, "transfer_id": "fast"},
        {"service_date": "20261120", "station": "Bern", "prediction_supported": True,
         "departure_seconds": 21900, "arrival_seconds": 25500, "predicted_risk": 0.006, "transfer_id": "safe"},
        {"service_date": "20261120", "station": None, "prediction_supported": False,
         "departure_seconds": 21900, "arrival_seconds": 25320, "predicted_risk": None, "transfer_id": None},
    ])
    grid = {"start": "06:00:00", "end_inclusive": "06:00:00", "departure_window_seconds": 3600,
            "step_seconds": 60}
    requests, exposures = audit_requests(routes, ["20261120", "20261121"], grid, 60, 0.001)
    assert requests.transfer_only_tradeoff.tolist() == [True, False]
    assert requests.competitive_tradeoff.tolist() == [False, False]
    assert exposures.empty


def test_second_choice_is_ranked_on_marginal_events():
    sets = {"existing": ["X"], "risk": ["A", "B", "C"], "clone": ["A", "B"], "complement": ["D", "E"]}
    events, requests = {}, {}
    for od, ids in sets.items():
        events[od] = pd.DataFrame([
            {"transfer_id": value, "service_date": "20261121", "station": "Bern",
             "prediction_supported": True, "tight_supported": od == "risk",
             "incoming_trip_id": value, "outgoing_trip_id": value, "incoming_stop_sequence": 2,
             "outgoing_stop_sequence": 1, "incoming_train_number": value, "outgoing_train_number": value,
             "transfer_arrival": "08:00:00", "transfer_departure": "08:10:00"}
            for value in ids
        ])
        requests[od] = pd.DataFrame([{
            "service_date": "20261121", "n_direct": 0, "n_eligible_transfers": 2, "n_supported_transfers": 2,
            "transfer_only_tradeoff": True, "competitive_tradeoff": True, "tradeoff_transfer_ids": ids,
        }])
    gate = {"minimum_unique_transfer_ratio": 0.5, "minimum_unique_events": 1,
            "minimum_prediction_coverage": 0.9, "minimum_tradeoff_request_rate": 0.2}
    selections, rounds = choose_ods(["existing"], ["risk", "clone", "complement"], events, requests, gate)
    assert [result["od"] for result in selections] == ["risk", "complement"]
    eliminated = rounds.loc[rounds["round"].eq("decision") & rounds.od.eq("clone")].iloc[0]
    assert eliminated.n_unique_events == 0
    assert eliminated.marginal_tradeoff_rate == 0
