"""Build a shared schedule-only candidate pool for several OD pairs."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from src.evaluation.build_historical_transfer_sample import GTFS, transfer_identifier, transfer_key
from src.evaluation.build_historical_transfer_window import SCREENING_CONFIG, group_dates
from src.evaluation.screen_routing_ods import (
    TransferRules, build_candidates, load_timetable, read_csv, seconds, station_id, station_maps,
)
from src.risk.prepare_dataset import ROOT, sha256

from .replay import DEFAULT_PLAN, read_plan

DEFAULT_SCREEN = ROOT / "experiments/configs/od_screening_diversity_v1.json"
DEFAULT_CACHE = GTFS / "od_screening_diversity_v1"
FEED_INPUTS = ("feed_info.txt", "stops.txt", "trips.txt", "routes.txt", "calendar.txt",
               "calendar_dates.txt", "stop_times.txt", "transfers.txt", "frequencies.txt")
COLUMNS = ["origin", "destination", "service_date", "gtfs_version", "route_id", "station",
           "departure_seconds", "arrival_seconds", "transfer_id", "planned_slack_seconds",
           "min_transfer_seconds", "transfer_arrival", "transfer_departure",
           "incoming_trip_id", "outgoing_trip_id", "incoming_stop_sequence", "outgoing_stop_sequence",
           "incoming_train_number", "outgoing_train_number"]


def od_name(pair):
    return " → ".join(pair)


def route_record(route, day, version):
    date = day.strftime("%Y%m%d")
    row = {"origin": route["origin"], "destination": route["destination"], "service_date": date,
           "gtfs_version": version, "route_id": f"{date}-{route['candidate_id']}",
           "departure_seconds": route["dep"], "arrival_seconds": route["arr"]}
    if route["transfers"]:
        incoming, outgoing = route["_transfer"]
        row.update(
            station=route["via"],
            transfer_id=transfer_identifier(transfer_key(date, incoming, outgoing, route["min_transfer_seconds"])),
            planned_slack_seconds=route["planned_slack_seconds"], min_transfer_seconds=route["min_transfer_seconds"],
            transfer_arrival=route["transfer_arrival"], transfer_departure=route["transfer_departure"],
            incoming_trip_id=incoming["trip_id"], outgoing_trip_id=outgoing["trip_id"],
            incoming_stop_sequence=incoming["stop_sequence"], outgoing_stop_sequence=outgoing["stop_sequence"],
            incoming_train_number=incoming.get("trip_short_name"),
            outgoing_train_number=outgoing.get("trip_short_name"),
        )
    return row


def open_feed(source, stage):
    if source.is_dir():
        return source
    feed = stage / source.stem
    with ZipFile(source) as archive:
        names = set(archive.namelist())
        archive.extractall(feed, [name for name in FEED_INPUTS if name in names])
    return feed


def route_batches(version, days, feed, pairs, config):
    stops = {row["stop_id"]: row for row in read_csv(feed / "stops.txt")}
    roots, aliases = station_maps(stops)
    requested = {name for pair in pairs for name in pair}
    ids = {name: station_id({"name": name}, stops) for name in sorted(requested)}
    if len(ids) != len(set(ids.values())):
        raise ValueError("The configured station names resolve to duplicate station IDs")
    origins_by_destination = defaultdict(set)
    for origin, destination in pairs:
        origins_by_destination[destination].add(ids[origin])
    stations = set(ids.values())
    cache = {} if len(days) > 1 else None
    start, stop = (seconds(config[key]) for key in ("departure_start", "departure_end_exclusive"))
    for day in days:
        trips, active, info, _, _ = load_timetable(
            feed, datetime.combine(day, datetime.min.time()), config, stops, roots, stations, cache,
        )
        if info["feed_version"] != version:
            raise ValueError(f"Unexpected GTFS version for {day}: {info['feed_version']}")
        rules = TransferRules(feed, active, trips, roots)
        routes = []
        for destination, origins in origins_by_destination.items():
            batch, _ = build_candidates(trips, origins, ids[destination], rules, start, stop, config)
            routes.extend(batch)
        yield day, routes, aliases


def schedule_feed(version, days, source, pairs, config, checkpoint, evidence):
    with TemporaryDirectory(dir=checkpoint.parent) as directory:
        stage = Path(directory)
        feed = open_feed(source, stage)
        records = []
        for day, routes, _ in route_batches(version, days, feed, pairs, config):
            records.extend(route_record(route, day, version) for route in routes)
            print(f"{day}: generated all {len(pairs)} OD pools from GTFS {version}", flush=True)
        table = pd.DataFrame.from_records(records, columns=COLUMNS)
        if table.duplicated(["origin", "destination", "route_id"]).any():
            raise ValueError("A scheduled itinerary appears twice for an OD")
        parquet = stage / checkpoint.name
        table.to_parquet(parquet, index=False)
        parquet.replace(checkpoint)
        manifest = stage / f"{version}.json"
        manifest.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        manifest.replace(checkpoint.with_suffix(".json"))


def prepare_schedule(config_path=DEFAULT_SCREEN, gtfs_root=GTFS, cache_dir=DEFAULT_CACHE, workers=3):
    plan = json.loads(config_path.read_text(encoding="utf-8"))
    pairs = [tuple(pair) for pair in plan["baseline_ods"] + plan["candidate_ods"]]
    if len(pairs) != len(set(pairs)) or any(origin == destination for origin, destination in pairs):
        raise ValueError("OD pairs must be unique and their endpoints distinct")
    frozen = read_plan(DEFAULT_PLAN)
    publications = {version: (released, item) for version, released, item in frozen["gtfs_publications"]}
    days_by_feed = group_dates({**plan, "gtfs_publications": frozen["gtfs_publications"]})
    screening = json.loads(SCREENING_CONFIG.read_text(encoding="utf-8"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    evidence, completed, pending = {}, [], []
    code_files = [Path(__file__), ROOT / "src/evaluation/screen_routing_ods.py",
                  ROOT / "src/evaluation/build_historical_transfer_sample.py"]
    code = {str(path.relative_to(ROOT)): sha256(path) for path in code_files}
    for version, days in days_by_feed.items():
        base = gtfs_root / f"gtfs_fp2026_{version}"
        source = base if base.is_dir() else base.with_suffix(".zip")
        if source.is_dir():
            digests = {name: sha256(source / name) for name in FEED_INPUTS if (source / name).is_file()}
        else:
            digests = {source.name: sha256(source)}
        release, resource = publications[version]
        record = {"version": version, "published_at": release, "resource_id": resource, "sha256": digests,
                  "days": [day.isoformat() for day in days], "config_sha256": sha256(config_path),
                  "routing_config_sha256": sha256(SCREENING_CONFIG), "code_sha256": code}
        evidence[version] = record
        parquet = cache_dir / f"{version}.parquet"
        manifest = parquet.with_suffix(".json")
        completed.append(parquet)
        if not (parquet.is_file() and manifest.is_file()
                and json.loads(manifest.read_text(encoding="utf-8")) == record):
            manifest.unlink(missing_ok=True)
            pending.append((version, days, source, pairs, screening, parquet, record))
    if pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
            futures = [pool.submit(schedule_feed, *params) for params in pending]
            for future in futures:
                future.result()
    return plan, pd.concat([pd.read_parquet(path) for path in completed], ignore_index=True), list(evidence.values())
