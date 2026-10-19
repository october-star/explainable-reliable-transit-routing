#!/usr/bin/env python3
"""Extract planned time-vs-transfer-slack tradeoffs and annotate historical replay.

Input: ONE ROW per scheduled one-transfer route in a normalized CSV. The schedule
is the only source used for the route frontier and example selection. Historical
REAL outcomes are attached afterwards for illustration, never for selection.

For the frozen OD-screening run, create the normalized input with
export_od_screening_tradeoffs.py. --column-map remains available for other runs.

Python >= 3.9, standard library only.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from collections import Counter

TZ = ZoneInfo("Europe/Zurich")
REQUIRED = (
    "route_id", "origin", "destination", "service_date", "departure_time",
    "arrival_time", "transfer_station", "transfer_arrival_plan",
    "transfer_departure_plan", "min_transfer_seconds", "from_trip_id", "to_trip_id"
)
HISTORY = (
    "transfer_arrival_real", "transfer_departure_real", "arrival_status",
    "departure_status", "arrival_strict_match", "departure_strict_match",
    "cancelled", "not_stopping", "disruption_confirmed"
)
ALL_FIELDS = REQUIRED + HISTORY


def parse_date(s: str) -> date:
    s = s.strip()
    return datetime.strptime(s, "%Y%m%d" if len(s) == 8 and s.isdigit() else "%Y-%m-%d").date()


def seconds_of_clock(s: str) -> int:
    try:
        h, m, sec = map(int, s.strip().split(":"))
    except Exception as exc:
        raise ValueError(f"Expected HH:MM:SS GTFS clock time, got {s!r}") from exc
    if h < 0 or not 0 <= m < 60 or not 0 <= sec < 60:
        raise ValueError(f"Invalid GTFS clock time: {s!r}")
    return h * 3600 + m * 60 + sec


def localize_unambiguous(dt: datetime) -> datetime:
    """Never silently choose a DST-fold or a nonexistent local clock time."""
    naive = dt.replace(tzinfo=None)
    f0 = naive.replace(tzinfo=TZ, fold=0)
    f1 = naive.replace(tzinfo=TZ, fold=1)
    if f0.utcoffset() != f1.utcoffset():
        raise ValueError(f"Ambiguous or nonexistent Europe/Zurich local time: {naive.isoformat()}")
    if f0.astimezone(timezone.utc).astimezone(TZ).replace(tzinfo=None) != naive:
        raise ValueError(f"Nonexistent Europe/Zurich local time: {naive.isoformat()}")
    return f0


def elapsed_seconds(start: datetime, end: datetime) -> int:
    # Convert to UTC, because subtraction within the same zone can ignore DST changes.
    return int((end.astimezone(timezone.utc)-start.astimezone(timezone.utc)).total_seconds())


def planned_datetime(s: str, operating_day: date) -> datetime:
    s = s.strip()
    if "T" in s or " " in s:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return localize_unambiguous(dt) if dt.tzinfo is None else dt.astimezone(TZ)
    # Preserves GTFS clock hours >=24 without modulo arithmetic.
    dt = datetime.combine(operating_day, time(0)) + timedelta(seconds=seconds_of_clock(s))
    return localize_unambiguous(dt)


def actual_datetime(s: str) -> datetime:
    # Require FULL timestamps. Never guess the calendar date of a REAL event.
    if not s or ("T" not in s and " " not in s):
        raise ValueError("REAL observation must include the actual calendar date")
    dt = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    return localize_unambiguous(dt) if dt.tzinfo is None else dt.astimezone(TZ)


def true_value(s: str) -> bool:
    return str(s).strip().lower() in {"true", "1", "yes", "y", "ja"}


def iso(dt: datetime | None) -> str:
    return dt.isoformat(timespec="seconds") if dt else ""


@dataclass(frozen=True)
class Route:
    route_id: str
    origin: str
    destination: str
    operating_day: date
    departure: datetime
    arrival: datetime
    station: str
    transfer_arrival: datetime
    transfer_departure: datetime
    min_transfer_seconds: int
    from_trip: str
    to_trip: str
    raw: dict[str, str]

    @property
    def slack_seconds(self) -> int:
        return elapsed_seconds(self.transfer_arrival, self.transfer_departure) - self.min_transfer_seconds

    @property
    def journey_seconds(self) -> int:
        return elapsed_seconds(self.departure, self.arrival)


def load_routes(path: Path, mapping: dict[str, str], origin: str, destination: str,
                target_day: date, max_journey: int, max_transfer: int) -> tuple[list[Route], dict]:
    kept: list[Route] = []
    exclusions: Counter = Counter()
    ids: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("Candidate CSV has no header")
        missing = [f"{k} -> {mapping.get(k,k)}" for k in REQUIRED if mapping.get(k, k) not in reader.fieldnames]
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing) +
                             "\nUse --inspect or --column-map to map export fields.")
        for line_no, row in enumerate(reader, start=2):
            get = lambda k: str(row.get(mapping.get(k, k), "") or "").strip()
            if get("origin") != origin or get("destination") != destination or parse_date(get("service_date")) != target_day:
                continue
            try:
                d = planned_datetime(get("departure_time"), target_day)
                a = planned_datetime(get("arrival_time"), target_day)
                ta = planned_datetime(get("transfer_arrival_plan"), target_day)
                td = planned_datetime(get("transfer_departure_plan"), target_day)
                m = int(get("min_transfer_seconds"))
            except Exception as exc:
                raise ValueError(f"Bad schedule input on CSV row {line_no}: {exc}") from exc
            rid = get("route_id")
            if not rid or not get("from_trip_id") or not get("to_trip_id"):
                raise ValueError(f"Missing route/trip identity on CSV row {line_no}")
            if rid in ids:
                raise ValueError(f"Duplicate route_id {rid!r}. Export exactly one row per scheduled candidate.")
            ids.add(rid)
            if not (d <= ta < td <= a) or m < 0:
                exclusions["invalid_schedule_order"] += 1
                continue
            if elapsed_seconds(ta, td) > max_transfer * 60:
                exclusions["transfer_window_too_long"] += 1
                continue
            if elapsed_seconds(ta, td) < m:
                exclusions["below_minimum_transfer"] += 1
                continue
            if elapsed_seconds(d, a) > max_journey * 60:
                exclusions["journey_too_long"] += 1
                continue
            raw = {k: str(v or "").strip() for k, v in row.items()}
            kept.append(Route(rid, origin, destination, target_day, d, a, get("transfer_station"),
                              ta, td, m, get("from_trip_id"), get("to_trip_id"), raw))
    return kept, dict(exclusions)


def replay(r: Route) -> tuple[str, str, str, str]:
    """Return (label, reason, actual_slack_seconds, notes). Label is 0/1/UNKNOWN.

    In particular, do NOT treat a cancellation without confirmed event identity
    as a known failure, nor a missing REAL event as zero delay.
    """
    get = lambda k: r.raw.get(k, "").strip()
    if true_value(get("cancelled")) or true_value(get("not_stopping")):
        if true_value(get("disruption_confirmed")):
            return "1", "cancelled" if true_value(get("cancelled")) else "not_stopping", "", "confirmed_event"
        return "UNKNOWN", "unverified_disruption", "", "requires confirmed event match"
    if not (get("cancelled") and get("not_stopping")):
        return "UNKNOWN", "history_fields_missing", "", "no validated disruption flags"
    if not (true_value(get("arrival_strict_match")) and true_value(get("departure_strict_match"))):
        return "UNKNOWN", "unverified_event_match", "", "no unique strict event association"
    if get("arrival_status").upper() != "REAL" or get("departure_status").upper() != "REAL":
        return "UNKNOWN", "missing_REAL", "", "actual arrival/departure not both REAL"
    try:
        real_a = actual_datetime(get("transfer_arrival_real"))
        real_d = actual_datetime(get("transfer_departure_real"))
    except ValueError:
        return "UNKNOWN", "invalid_REAL_timestamp", "", "actual date/time not verified"
    slack = elapsed_seconds(real_a, real_d) - r.min_transfer_seconds
    return ("1", "insufficient_time", str(slack), "strict REAL") if slack < 0 else (
        "0", "timing_feasible", str(slack), "strict REAL")


def non_dominated(routes: list[Route], earliest: datetime) -> list[Route]:
    # Minimize arrival minus earliest; maximize planned transfer slack.
    # earliest is common to all routes, but use it to match request-based time definition.
    frontier = []
    for r in routes:
        t = elapsed_seconds(earliest, r.arrival)
        dominated = any(elapsed_seconds(earliest, x.arrival) <= t and x.slack_seconds >= r.slack_seconds
                        and (elapsed_seconds(earliest, x.arrival) < t or x.slack_seconds > r.slack_seconds)
                        for x in routes if x.route_id != r.route_id)
        if not dominated:
            frontier.append(r)
    return sorted(frontier, key=lambda r: (r.arrival, -r.slack_seconds, r.route_id))


def candidate_pairs(frontier: list[Route]) -> list[tuple[Route, Route]]:
    pairs = []
    for a in frontier:
        for b in frontier:
            # A faster (earlier arrival), but lower slack; B slower, larger slack.
            if a.arrival < b.arrival and a.slack_seconds < b.slack_seconds:
                pairs.append((a, b))
    return pairs


def plan_request_times(day: date, start_clock: str, end_clock: str,
                       window_minutes: int, step_seconds: int) -> list[datetime]:
    start_sec = seconds_of_clock(start_clock)
    end_sec = seconds_of_clock(end_clock)
    end_last = end_sec - window_minutes * 60
    if step_seconds <= 0 or end_last < start_sec:
        raise ValueError("Invalid request horizon/window/step")
    zero = datetime.combine(day, time(0), tzinfo=TZ)
    return [zero + timedelta(seconds=s) for s in range(start_sec, end_last + 1, step_seconds)]


def example_score(p: dict) -> float:
    # Entirely PLAN-BASED. The history is never used in this selection score.
    dt = float(p["arrival_gap_minutes"])
    ds = float(p["slack_gap_minutes"])
    when = datetime.fromisoformat(p["earliest_departure"])
    return (8 if p["a_station"] != p["b_station"] else 0) + min(ds, 20)*1.2 \
           - abs(dt-8)*0.6 + (2 if when.minute in {0, 15, 30, 45} else 0)


def enrich_pair(q: datetime, a: Route, b: Route, lead: int) -> dict:
    d: dict = {
        "earliest_departure": iso(q), "as_of_time": iso(q-timedelta(minutes=lead)),
        "a_id": a.route_id, "a_station": a.station, "a_from_trip": a.from_trip,
        "a_to_trip": a.to_trip, "a_departure": iso(a.departure), "a_transfer_arrival": iso(a.transfer_arrival),
        "a_transfer_departure": iso(a.transfer_departure), "a_arrival": iso(a.arrival),
        "a_min_transfer_seconds": a.min_transfer_seconds,
        "a_transfer_rule_source_line": a.raw.get("transfer_rule_source_line", ""),
        "a_transfer_arrival_stop_id": a.raw.get("transfer_arrival_stop_id", ""),
        "a_transfer_arrival_stop_sequence": a.raw.get("transfer_arrival_stop_sequence", ""),
        "a_transfer_departure_stop_id": a.raw.get("transfer_departure_stop_id", ""),
        "a_transfer_departure_stop_sequence": a.raw.get("transfer_departure_stop_sequence", ""),
        "a_total_minutes": round(elapsed_seconds(q, a.arrival)/60, 2), "a_slack_seconds": a.slack_seconds,
        "b_id": b.route_id, "b_station": b.station, "b_from_trip": b.from_trip,
        "b_to_trip": b.to_trip, "b_departure": iso(b.departure), "b_transfer_arrival": iso(b.transfer_arrival),
        "b_transfer_departure": iso(b.transfer_departure), "b_arrival": iso(b.arrival),
        "b_min_transfer_seconds": b.min_transfer_seconds,
        "b_transfer_rule_source_line": b.raw.get("transfer_rule_source_line", ""),
        "b_transfer_arrival_stop_id": b.raw.get("transfer_arrival_stop_id", ""),
        "b_transfer_arrival_stop_sequence": b.raw.get("transfer_arrival_stop_sequence", ""),
        "b_transfer_departure_stop_id": b.raw.get("transfer_departure_stop_id", ""),
        "b_transfer_departure_stop_sequence": b.raw.get("transfer_departure_stop_sequence", ""),
        "b_total_minutes": round(elapsed_seconds(q, b.arrival)/60, 2), "b_slack_seconds": b.slack_seconds,
        "arrival_gap_minutes": round(elapsed_seconds(a.arrival, b.arrival)/60, 2),
        "slack_gap_minutes": round((b.slack_seconds-a.slack_seconds)/60, 2),
    }
    return d


def annotate_pair(p: dict, by_id: dict[str, Route]) -> dict:
    out = dict(p)
    for key in ("a", "b"):
        label, reason, slack, notes = replay(by_id[p[f"{key}_id"]])
        out[f"{key}_historical_label"] = label
        out[f"{key}_historical_reason"] = reason
        out[f"{key}_historical_slack_seconds"] = slack
        out[f"{key}_replay_notes"] = notes
    out["explanation"] = "planned_time_vs_planned_slack_only; historical labels are annotations"
    return out


def write_csv(path: Path, data: list[dict], keys: list[str] | None = None) -> None:
    fieldnames = keys or (list(data[0]) if data else [])
    with path.open("w", encoding="utf-8", newline="") as file:
        if not fieldnames:
            file.write("# no rows\n")
            return
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def slide_markdown(pairs: list[dict], origin: str, dest: str) -> str:
    lines = [f"# Transfer trade-off examples — {origin} → {dest}", "",
             "Scheduled comparison; historical observations are annotations, not predicted probabilities.", ""]
    if not pairs:
        lines += ["No representative pair met the user-specified filters. Relax --min-slack-gap-seconds / --min-time-gap-minutes.", ""]
    for i, p in enumerate(pairs, 1):
        lines += [f"## Example {i} · earliest departure {p['earliest_departure']}", "",
                  "| Metric | Route A: faster | Route B: larger planned slack |",
                  "| --- | --- | --- |",
                  f"| Via | {p['a_station']} | {p['b_station']} |",
                  f"| Train pair | {p['a_from_trip']} → {p['a_to_trip']} | {p['b_from_trip']} → {p['b_to_trip']} |",
                  f"| Origin departure / Luzern arrival | {p['a_departure']} / {p['a_arrival']} | {p['b_departure']} / {p['b_arrival']} |",
                  f"| Transfer planned arrival / departure | {p['a_transfer_arrival']} / {p['a_transfer_departure']} | {p['b_transfer_arrival']} / {p['b_transfer_departure']} |",
                  f"| Transfer stops (arrival → departure) | {p['a_transfer_arrival_stop_id']} #{p['a_transfer_arrival_stop_sequence']} → {p['a_transfer_departure_stop_id']} #{p['a_transfer_departure_stop_sequence']} | {p['b_transfer_arrival_stop_id']} #{p['b_transfer_arrival_stop_sequence']} → {p['b_transfer_departure_stop_id']} #{p['b_transfer_departure_stop_sequence']} |",
                  f"| Explicit GTFS rule | type 2, line {p['a_transfer_rule_source_line']}, min {p['a_min_transfer_seconds']} s | type 2, line {p['b_transfer_rule_source_line']}, min {p['b_min_transfer_seconds']} s |",
                  f"| Total time from request | {p['a_total_minutes']} min | {p['b_total_minutes']} min |",
                  f"| Planned transfer slack | {p['a_slack_seconds']} s | {p['b_slack_seconds']} s |",
                  f"| Historical label | {p['a_historical_label']} ({p['a_historical_reason']}) | {p['b_historical_label']} ({p['b_historical_reason']}) |",
                  f"| Historical slack | {p['a_historical_slack_seconds'] or 'N/A'} s | {p['b_historical_slack_seconds'] or 'N/A'} s |",
                  "", "**Caution:** A larger scheduled buffer is not evidence of lower predicted failure probability.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--candidates", required=True, type=Path, help="Prevalidated one-transfer candidate CSV")
    ap.add_argument("--column-map", type=Path, help="JSON mapping canonical field -> source CSV field")
    ap.add_argument("--inspect", action="store_true", help="Print header fields and stop")
    ap.add_argument("--origin", default="Biel/Bienne")
    ap.add_argument("--destination", default="Luzern")
    ap.add_argument("--service-date", default="20260917")
    ap.add_argument("--start", default="06:00:00")
    ap.add_argument("--end-exclusive", default="22:00:00")
    ap.add_argument("--window-minutes", type=int, default=60)
    ap.add_argument("--request-step-seconds", type=int, default=60)
    ap.add_argument("--lead-minutes", type=int, default=10)
    ap.add_argument("--max-journey-minutes", type=int, default=180)
    ap.add_argument("--max-transfer-minutes", type=int, default=60)
    ap.add_argument("--min-time-gap-minutes", type=float, default=0)
    ap.add_argument("--max-time-gap-minutes", type=float, default=120)
    ap.add_argument("--min-slack-gap-seconds", type=int, default=0)
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("outputs/transfer_tradeoff_examples/20260917"))
    args = ap.parse_args()

    if args.inspect:
        with args.candidates.open(encoding="utf-8-sig", newline="") as f:
            print("CSV headers:", csv.DictReader(f).fieldnames)
        print("Required canonical:", ", ".join(REQUIRED))
        print("Optional replay:", ", ".join(HISTORY))
        return
    mapping = json.loads(args.column_map.read_text(encoding="utf-8")) if args.column_map else {}
    if not isinstance(mapping, dict):
        raise ValueError("--column-map must be a JSON object")
    day = parse_date(args.service_date)
    routes, excluded = load_routes(args.candidates, mapping, args.origin, args.destination,
                                   day, args.max_journey_minutes, args.max_transfer_minutes)
    by_id = {r.route_id: r for r in routes}
    starts = plan_request_times(day, args.start, args.end_exclusive,
                                args.window_minutes, args.request_step_seconds)
    all_pairs = []
    req_summary = []
    for earliest in starts:
        window_end = earliest + timedelta(minutes=args.window_minutes)
        feasible = [r for r in routes if earliest <= r.departure < window_end]
        nd = non_dominated(feasible, earliest)
        ps = candidate_pairs(nd)
        req_summary.append({"earliest_departure": iso(earliest), "n_candidates": len(feasible),
                            "n_nd_routes": len(nd), "n_tradeoff_pairs": len(ps),
                            "has_tradeoff": int(bool(ps))})
        for a, b in ps:
            record = enrich_pair(earliest, a, b, args.lead_minutes)
            if (record["arrival_gap_minutes"] >= args.min_time_gap_minutes and
                record["arrival_gap_minutes"] <= args.max_time_gap_minutes and
                record["slack_gap_minutes"]*60 >= args.min_slack_gap_seconds):
                all_pairs.append(record)

    # Representative selection is PLAN-ONLY and deterministic, before historical labels.
    examples = []
    used_pair_ids = set()
    for p in sorted(all_pairs, key=lambda p: (-example_score(p), p["earliest_departure"], p["a_id"], p["b_id"])):
        pair_id = (p["a_id"], p["b_id"])
        if pair_id in used_pair_ids:
            continue
        q = datetime.fromisoformat(p["earliest_departure"])
        if any(abs((q-datetime.fromisoformat(prev["earliest_departure"])).total_seconds()) < 15*60 for prev in examples):
            continue
        examples.append(p)
        used_pair_ids.add(pair_id)
        if len(examples) >= args.max_examples:
            break
    if len(examples) < args.max_examples:
        for p in sorted(all_pairs, key=lambda p: (-example_score(p), p["earliest_departure"], p["a_id"], p["b_id"])):
            pair_id = (p["a_id"], p["b_id"])
            if pair_id not in used_pair_ids:
                examples.append(p)
                used_pair_ids.add(pair_id)
            if len(examples) >= args.max_examples:
                break
    # Historical labels now attached; they do not change selected routes.
    examples = [annotate_pair(p, by_id) for p in examples]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "request_summary.csv", req_summary)
    write_csv(args.out / "all_planned_tradeoff_pairs.csv", all_pairs)
    write_csv(args.out / "representative_pairs.csv", examples, list(enrich_pair(starts[0], routes[0], routes[0], args.lead_minutes)) +
              ["a_historical_label", "a_historical_reason", "a_historical_slack_seconds", "a_replay_notes",
               "b_historical_label", "b_historical_reason", "b_historical_slack_seconds", "b_replay_notes", "explanation"]
              if routes and starts else None)
    (args.out / "slide_examples.md").write_text(slide_markdown(examples, args.origin, args.destination), encoding="utf-8")
    summary = {"service_date": args.service_date, "origin": args.origin, "destination": args.destination,
               "candidate_rows_used": len(routes), "candidate_exclusions": excluded,
               "request_count": len(starts), "nonempty_requests": sum(x["n_candidates"] > 0 for x in req_summary),
               "requests_with_planned_time_slack_tradeoff": sum(x["has_tradeoff"] for x in req_summary),
               "tradeoff_pairs_in_full_request_grid_after_thresholds": len(all_pairs),
               "unique_route_pairs_after_thresholds": len({(p["a_id"],p["b_id"]) for p in all_pairs}),
               "representative_pair_count": len(examples),
               "selection_used_historical_outcomes": False, "risk_probability_estimated": False,
               "evaluation_mode": "retrospective_schedule_based",
               "tradeoff_definition": "Both Pareto-nondominated; A arrives earlier, A has less planned transfer slack",
               "history_labels_are": "strict historical replay annotations; never predicted risks",
               "parameters": {"window_minutes": args.window_minutes, "step_seconds": args.request_step_seconds,
                              "min_time_gap_minutes": args.min_time_gap_minutes,
                              "max_time_gap_minutes": args.max_time_gap_minutes,
                              "min_slack_gap_seconds": args.min_slack_gap_seconds}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Output directory:", args.out)


if __name__ == "__main__":
    main()
