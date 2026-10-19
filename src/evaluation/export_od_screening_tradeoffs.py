"""Export the frozen OD-screening candidates for extract_transfer_tradeoffs.py.

This adapter reads the already enumerated schedule and matched visits. It never
regenerates or filters candidates using IST. The four GTFS event keys are checked
against the frozen visit table; only the two transfer events enter REAL replay.

Run from the repository root:
  python -m src.evaluation.export_od_screening_tradeoffs
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, time, timedelta
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from src.data.validate_delay_links import transfer_outcome
from src.evaluation.extract_transfer_tradeoffs import ALL_FIELDS, parse_date, seconds_of_clock

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCREEN = ROOT / "outputs/od_screening/20260917"
DEFAULT_OUT = ROOT / "outputs/transfer_tradeoff_examples/20260917"
EXTRA_FIELDS = (
    "origin_station_id", "destination_station_id", "transfer_station_id",
    "origin_stop_id", "origin_stop_sequence", "transfer_arrival_stop_id",
    "transfer_arrival_stop_sequence", "transfer_departure_stop_id",
    "transfer_departure_stop_sequence", "destination_stop_id",
    "destination_stop_sequence", "from_platform", "to_platform",
    "transfer_rule_type", "transfer_rule_source_line",
    "rule_from_stop_id", "rule_to_stop_id", "rule_from_route_id",
    "rule_to_route_id", "rule_from_trip_id", "rule_to_trip_id",
    "rule_service_id", "rule_min_transfer_time",
    "planned_transfer_seconds", "planned_slack_seconds",
    "gtfs_required_event_keys", "from_original_trip_id", "to_original_trip_id",
    "arrival_match_status", "departure_match_status",
    "arrival_ist_source_line", "departure_ist_source_line",
    "validated_transfer_outcome", "validated_replay_slack_seconds",
)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def real_iso(value: str, service_day: str) -> str:
    if value == "":
        return ""
    day = parse_date(service_day)
    local = datetime.combine(day, time(0)) + timedelta(seconds=int(value))
    return local.replace(tzinfo=ZoneInfo("Europe/Zurich")).isoformat(timespec="seconds")


def event_visits(candidate: dict[str, str], visits: dict[tuple[str, int], dict[str, str]]) -> list[dict[str, str]]:
    keys = json.loads(candidate["required_event_keys"])
    expected = [
        (candidate["first_trip_id"], "departure"),
        (candidate["first_trip_id"], "arrival"),
        (candidate["second_trip_id"], "departure"),
        (candidate["second_trip_id"], "arrival"),
    ]
    if len(keys) != 4 or [(k[0], k[2]) for k in keys] != expected:
        raise ValueError(f"Invalid four-event identity for {candidate['candidate_id']}")
    try:
        selected = [visits[(trip, int(seq))] for trip, seq, _ in keys]
    except KeyError as error:
        raise ValueError(f"Missing GTFS stop visit for {candidate['candidate_id']}: {error}") from error
    if selected[0]["departure_time"] != candidate["departure"] or selected[1]["arrival_time"] != candidate["transfer_arrival"]:
        raise ValueError(f"First leg schedule conflict for {candidate['candidate_id']}")
    if selected[2]["departure_time"] != candidate["transfer_departure"] or selected[3]["arrival_time"] != candidate["arrival"]:
        raise ValueError(f"Second leg schedule conflict for {candidate['candidate_id']}")
    if (selected[1]["station_stop_id"] != candidate["via_station_id"]
            or selected[2]["station_stop_id"] != candidate["via_station_id"]
            or selected[1]["stop_id"] != candidate["from_stop_id"]
            or selected[2]["stop_id"] != candidate["to_stop_id"]):
        raise ValueError(f"Transfer station/stop conflict for {candidate['candidate_id']}")
    return selected


def selected_transfer_rules(path: Path, source_lines: set[int]) -> dict[int, dict[str, str]]:
    found = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if line in source_lines:
                found[line] = row
                if len(found) == len(source_lines):
                    break
    if set(found) != source_lines:
        raise ValueError("GTFS transfer rule source line missing")
    return found


def normalize(candidate: dict[str, str], visits: dict[tuple[str, int], dict[str, str]],
              day: str, rule: dict[str, str]) -> dict[str, str]:
    origin, incoming, outgoing, destination = event_visits(candidate, visits)
    minimum = int(candidate["min_transfer_seconds"])
    # The frozen CSV serializes numeric seconds as text; the validated replay
    # helper expects the same numeric row representation used during screening.
    replay_in = dict(incoming)
    replay_out = dict(outgoing)
    for visit, field in ((replay_in, "arrival"), (replay_out, "departure")):
        visit[field + "_seconds"] = int(visit[field + "_seconds"])
        real = visit.get(field + "_real_seconds", "")
        visit[field + "_real_seconds"] = int(real) if real != "" else ""
    replay = transfer_outcome(replay_in, replay_out, minimum)
    gap = seconds_of_clock(candidate["transfer_departure"]) - seconds_of_clock(candidate["transfer_arrival"])
    if (gap != int(candidate["planned_transfer_seconds"])
            or gap - minimum != int(candidate["planned_slack_seconds"])
            or replay["planned_transfer_seconds"] != gap):
        raise ValueError(f"Transfer rule/slack conflict for {candidate['candidate_id']}")
    if (rule["transfer_type"] != "2" or rule["min_transfer_time"] != candidate["min_transfer_seconds"]):
        raise ValueError(f"GTFS transfer rule conflict for {candidate['candidate_id']}")

    # attach_observation and match_history already verified identity, scheduled
    # times, reverse uniqueness, cancellation and REAL status. Preserve their
    # usable seconds; never turn a forecast/missing value into a REAL timestamp.
    exact_in = incoming.get("match_status") == "exact"
    exact_out = outgoing.get("match_status") == "exact"
    cancelled = any(r.get("match_status") == "exact" and r.get("ist_FAELLT_AUS_TF") == "true"
                    for r in (incoming, outgoing))
    not_stopping = any(r.get("match_status") == "exact" and r.get("ist_DURCHFAHRT_TF") == "true"
                       for r in (incoming, outgoing))
    result = {
        "route_id": candidate["candidate_id"], "origin": candidate["origin"],
        "destination": candidate["destination"], "service_date": day,
        "departure_time": candidate["departure"], "arrival_time": candidate["arrival"],
        "transfer_station": candidate["via"],
        "transfer_arrival_plan": candidate["transfer_arrival"],
        "transfer_departure_plan": candidate["transfer_departure"],
        "min_transfer_seconds": candidate["min_transfer_seconds"],
        "from_trip_id": candidate["first_trip_id"], "to_trip_id": candidate["second_trip_id"],
        "transfer_arrival_real": real_iso(incoming.get("arrival_real_seconds", ""), day),
        "transfer_departure_real": real_iso(outgoing.get("departure_real_seconds", ""), day),
        "arrival_status": incoming.get("ist_AN_PROGNOSE_STATUS", ""),
        "departure_status": outgoing.get("ist_AB_PROGNOSE_STATUS", ""),
        "arrival_strict_match": str(exact_in).lower(),
        "departure_strict_match": str(exact_out).lower(),
        "cancelled": str(cancelled).lower(), "not_stopping": str(not_stopping).lower(),
        "disruption_confirmed": str(cancelled or not_stopping).lower(),
        "origin_station_id": candidate["origin_id"],
        "destination_station_id": destination["station_stop_id"],
        "transfer_station_id": candidate["via_station_id"],
        "origin_stop_id": origin["stop_id"], "origin_stop_sequence": origin["stop_sequence"],
        "transfer_arrival_stop_id": incoming["stop_id"],
        "transfer_arrival_stop_sequence": incoming["stop_sequence"],
        "transfer_departure_stop_id": outgoing["stop_id"],
        "transfer_departure_stop_sequence": outgoing["stop_sequence"],
        "destination_stop_id": destination["stop_id"],
        "destination_stop_sequence": destination["stop_sequence"],
        "from_platform": candidate["from_platform"], "to_platform": candidate["to_platform"],
        "transfer_rule_type": rule["transfer_type"],
        "transfer_rule_source_line": candidate["transfer_rule_source_line"],
        "rule_from_stop_id": rule["from_stop_id"], "rule_to_stop_id": rule["to_stop_id"],
        "rule_from_route_id": rule["from_route_id"], "rule_to_route_id": rule["to_route_id"],
        "rule_from_trip_id": rule["from_trip_id"], "rule_to_trip_id": rule["to_trip_id"],
        "rule_service_id": rule["service_id"], "rule_min_transfer_time": rule["min_transfer_time"],
        "planned_transfer_seconds": candidate["planned_transfer_seconds"],
        "planned_slack_seconds": candidate["planned_slack_seconds"],
        "gtfs_required_event_keys": candidate["required_event_keys"],
        "from_original_trip_id": incoming["original_trip_id"],
        "to_original_trip_id": outgoing["original_trip_id"],
        "arrival_match_status": incoming.get("match_status", ""),
        "departure_match_status": outgoing.get("match_status", ""),
        "arrival_ist_source_line": incoming.get("ist_source_line", ""),
        "departure_ist_source_line": outgoing.get("ist_source_line", ""),
        "validated_transfer_outcome": replay["transfer_outcome"],
        "validated_replay_slack_seconds": replay["replay_slack_seconds"],
    }
    return {k: str(v) for k, v in result.items()}


def export(screen: Path, output: Path, origin: str = "Biel/Bienne") -> dict:
    summary = json.loads((screen / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((screen / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("OD-screening run is incomplete")
    day = summary["operating_date"]
    destination = summary["config"]["destination"]["name"]
    candidates = [r for r in rows(screen / "scheduled_candidates.csv")
                  if r["origin"] == origin and r["destination"] == destination and r["kind"] == "one_transfer"]
    expected = summary["ods"][origin]
    if len(candidates) != expected["candidate_kind_counts"]["one_transfer"]:
        raise ValueError("Candidate count disagrees with frozen screening summary")
    if len({r["candidate_id"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate scheduled candidate IDs")
    visit_rows = rows(screen / "matched_visits.csv")
    visits = {(r["trip_id"], int(r["stop_sequence"])): r for r in visit_rows}
    if len(visits) != len(visit_rows):
        raise ValueError("Duplicate GTFS stop visits in historical audit")
    feed = ROOT / summary["config"]["feed_directory"]
    rule_lines = {int(r["transfer_rule_source_line"]) for r in candidates}
    rules = selected_transfer_rules(feed / "transfers.txt", rule_lines)
    normalized = [normalize(r, visits, day, rules[int(r["transfer_rule_source_line"])])
                  for r in candidates]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ALL_FIELDS) + list(EXTRA_FIELDS))
        writer.writeheader()
        writer.writerows(normalized)
    return {"service_date": day, "origin": origin, "destination": destination,
            "scheduled_candidate_rows": len(normalized), "history_used_for_candidate_selection": False,
            "source_schedule_sha256": sha256(screen / "scheduled_candidates.csv"),
            "source_visits_sha256": sha256(screen / "matched_visits.csv"),
            "source_transfer_rules_sha256": sha256(feed / "transfers.txt"),
            "output_csv": str(output), "output_sha256": sha256(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=DEFAULT_SCREEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT / "normalized_candidates.csv")
    parser.add_argument("--origin", default="Biel/Bienne")
    args = parser.parse_args()
    result = export(args.screen, args.output, args.origin)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
