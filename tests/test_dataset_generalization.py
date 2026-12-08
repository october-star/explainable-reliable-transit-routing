import pandas as pd
import pytest

from src.generalization import download
from src.generalization.replay import DEFAULT_PLAN, date_groups, read_plan
from src.generalization.risk import annotate_overlap, compare_od_skill
from src.routing.candidate_routes import request_pools


def test_replay_dates_use_publication_dates_rather_than_zip_names():
    groups = date_groups(read_plan(DEFAULT_PLAN), None)
    versions = {day.isoformat(): version for version, days in groups.items() for day in days}
    assert len(versions) == 20
    assert versions["2026-11-16"] == "20261111"
    assert versions["2026-11-23"] == "20261118"
    assert versions["2026-11-24"] == "20261121"
    assert versions["2026-12-03"] == "20261128"
    assert versions["2026-12-04"] == "20261202"


def test_shared_event_keeps_both_od_memberships_and_validates_the_label():
    base = {"service_date": "20261123", "destination": "Luzern", "station": "Olten",
            "gtfs_feed_version": "20261118", "planned_slack_seconds": 240,
            "min_transfer_seconds": 300, "planned_arrival": "10:00:00", "planned_departure": "10:09:00",
            "label": "feasible", "realized_slack_seconds": 120}
    rows = pd.DataFrame([
        dict(base, origin="Biel/Bienne", transfer_id="shared"),
        dict(base, origin="Neuchâtel", transfer_id="shared"),
        dict(base, origin="Neuchâtel", transfer_id="unique"),
    ])
    assert annotate_overlap(rows).event_overlap.tolist() == ["shared", "shared", "od_only"]
    rows.loc[0, "label"] = "insufficient_time"
    with pytest.raises(ValueError, match="disagrees"):
        annotate_overlap(rows)


def test_explicit_request_days_keep_a_day_with_no_trip_candidates():
    itineraries = pd.DataFrame([{
        "service_date": "20261123", "departure_seconds": 6 * 3600,
        "arrival_seconds": 7 * 3600, "route_id": "A",
    }])
    grid = {"start": "06:00:00", "end_inclusive": "06:00:00", "departure_window_seconds": 3600,
            "step_seconds": 60}
    requests, candidates = request_pools(itineraries, grid, service_dates=["20261123", "20261124"])
    assert requests.candidate_count.tolist() == [1, 0]
    assert candidates.route_id.tolist() == ["A"]


def test_cross_od_resampling_keeps_each_calendar_day_paired():
    data = pd.DataFrame([
        {"group": group, "service_date": day, "event_overlap": "od_only", "used_for_evaluation": True,
         "target": target, "M0_risk": 0.1, "M2b_risk": estimate}
        for group in ("D-E2", "D-E4")
        for day, target, estimate in [("20261124", 0, 0.02), ("20261125", 1, 0.3)]
    ])
    results = compare_od_skill(data, {"seed": 42, "draws": 100})
    assert set(results.event_scope) == {"all", "od_only"}
    assert results.brier_gain_delta_new_minus_original.eq(0).all()
    assert results.brier_gain_delta_ci_low.eq(0).all()
    assert results.brier_gain_delta_ci_high.eq(0).all()


def test_partial_download_restarts_at_the_first_missing_byte(tmp_path, monkeypatch):
    offsets = []

    def get_range(url, start, end, directory):
        offsets.append(start)
        return 9, '"version"', b"c" if start == 2 else b"def"

    monkeypatch.setattr(download, "range_response", get_range)
    part = tmp_path / "000000000000.part"
    part.write_bytes(b"ab")
    assert download.write_part("https://example.com/input", 9, '"version"', tmp_path, (0, 5)) == part
    assert part.read_bytes() == b"abcdef"
    assert offsets == [2, 3]
