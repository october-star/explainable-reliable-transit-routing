"""Create identical schedule-only request pools for the timing-risk corridor."""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import pandas as pd

from src.evaluation.build_historical_transfer_sample import GTFS, transfer_identifier, transfer_key
from src.evaluation.build_historical_transfer_window import SCREENING_CONFIG, WINDOW_CONFIG, group_dates, schedule_feed
from src.evaluation.screen_routing_ods import clock, seconds


def build_itineraries(start, end, gtfs_root=GTFS):
    plan = json.loads(WINDOW_CONFIG.read_text(encoding="utf-8"))
    screen = json.loads(SCREENING_CONFIG.read_text(encoding="utf-8"))
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    grouped = {version: [day for day in days if start <= day <= end]
               for version, days in group_dates(plan).items()}
    grouped = {version: days for version, days in grouped.items() if days}
    expected = set(pd.date_range(start, end).date)
    if not expected or {day for days in grouped.values() for day in days} != expected:
        raise ValueError("The test period must be covered by the frozen GTFS publication plan")
    with ProcessPoolExecutor(max_workers=min(3, len(grouped))) as pool:
        tasks = [pool.submit(schedule_feed, version, gtfs_root, days, screen) for version, days in grouped.items()]
        records = [record for task in tasks for day, schedule in task.result().items()
                   for record in itinerary_rows(day, schedule)]
    table = pd.DataFrame(records).sort_values(["service_date", "departure_seconds", "arrival_seconds", "route_id"])
    if not table.route_id.is_unique:
        raise ValueError("GTFS itinerary identifiers must be unique within the window")
    return table.reset_index(drop=True)


def itinerary_rows(day, schedule):
    candidates, version, _ = schedule
    date_key = day.strftime("%Y%m%d")
    for route in candidates:
        arrival, departure = route["_transfer"]
        key = transfer_key(date_key, arrival, departure, route["min_transfer_seconds"])
        yield {
            "service_date": date_key, "gtfs_feed_version": version, "route_id": f'{date_key}-{route["candidate_id"]}',
            "origin": route["origin"], "destination": route["destination"], "transfer_id": transfer_identifier(key),
            "station": route["via"], "planned_slack_seconds": route["planned_slack_seconds"],
            "min_transfer_seconds": route["min_transfer_seconds"], "departure_seconds": route["dep"],
            "arrival_seconds": route["arr"], "origin_departure": route["departure"],
            "destination_arrival": route["arrival"], "planned_arrival": route["transfer_arrival"],
            "planned_departure": route["transfer_departure"], "incoming_trip_id": arrival["trip_id"],
            "outgoing_trip_id": departure["trip_id"], "incoming_stop_sequence": arrival["stop_sequence"],
            "outgoing_stop_sequence": departure["stop_sequence"],
        }


def request_pools(itineraries, grid, *, service_dates=None):
    start, end = seconds(grid["start"]), seconds(grid["end_inclusive"])
    step, window = grid["step_seconds"], grid["departure_window_seconds"]
    if start is None or end is None or start > end or step <= 0 or window <= 0:
        raise ValueError("Invalid request grid")
    requests, batches = [], []
    groups = dict(tuple(itineraries.groupby("service_date", sort=True)))
    days = groups if service_dates is None else service_dates
    for day in days:
        group = groups.get(day, itineraries.iloc[:0])
        passages = group.sort_values("departure_seconds")
        departures = passages.departure_seconds.to_numpy()
        for earliest in range(start, end + 1, step):
            lo = departures.searchsorted(earliest, side="left")
            hi = departures.searchsorted(earliest + window, side="left")
            request_id = f"{day}-W{window}-{earliest:06d}"
            requests.append({
                "request_id": request_id, "service_date": day, "request_time": clock(earliest),
                "request_seconds": earliest, "departure_window_seconds": window, "candidate_count": hi - lo,
            })
            if hi == lo:
                continue
            routes = passages.iloc[lo:hi].assign(request_id=request_id, request_time=clock(earliest))
            routes["initial_wait_seconds"] = routes.departure_seconds - earliest
            routes["travel_time_seconds"] = routes.arrival_seconds - earliest
            routes["travel_time_minutes"] = routes.travel_time_seconds / 60
            batches.append(routes)
    if not batches:
        empty = itineraries.head(0).assign(request_id="", request_time="", initial_wait_seconds=0,
                                           travel_time_seconds=0, travel_time_minutes=0.0)
        return pd.DataFrame(requests), empty
    return pd.DataFrame(requests), pd.concat(batches, ignore_index=True)
