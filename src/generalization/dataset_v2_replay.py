"""Replay the frozen Dataset V2 OD set once per operating day."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.evaluation.build_historical_transfer_sample import GTFS, match_day, transfer_frame, transfer_key
from src.evaluation.build_historical_transfer_window import SCREENING_CONFIG, group_dates, match_archive_day
from src.risk.prepare_dataset import ROOT, sha256
from src.routing.candidate_routes import itinerary_rows

from .dataset_v2_selection import select_ods
from .od_schedule import open_feed, route_batches
from .replay import DEFAULT_PLAN, read_plan, sources_for_days

CONFIG = ROOT / "experiments/configs/dataset_v2.json"
CACHE = GTFS / "dataset_v2_replay"
NOVEMBER = GTFS / "window_20261012_20261122"


def read_config(config):
    plan = json.loads(config.read_text(encoding="utf-8"))
    reference, external = plan["reference_test"], plan["external_test"]
    if (date.fromisoformat(reference["end"]) + timedelta(days=1)).isoformat() != external["start"]:
        raise ValueError("The reference and external replay windows must be consecutive")
    return plan


def replay_plan(plan, through=None):
    previous = read_plan(DEFAULT_PLAN)
    start, end = plan["reference_test"]["start"], plan["external_test"]["end"]
    if through is not None and not start <= through <= end:
        raise ValueError("The replay cutoff is outside Dataset V2")
    return {**previous, "start": start, "end": through or end,
            "gtfs_publications": previous["gtfs_publications"] + plan["additional_gtfs_publications"],
            "ist_daily_resources": {**previous["ist_daily_resources"], **plan["additional_ist_daily_resources"]}}


def matching_candidates(day, routes):
    """Keep one representative itinerary per dated transfer for the IST matcher."""
    unique = {}
    date_key = day.strftime("%Y%m%d")
    for route in routes:
        incoming, outgoing = route["_transfer"]
        key = transfer_key(date_key, incoming, outgoing, route["min_transfer_seconds"])
        unique.setdefault(key, route)
    return list(unique.values())


def replay_feed(version, days, source, pairs, stations, routing, inputs, evidence, cache):
    with TemporaryDirectory(dir=cache) as directory:
        stage = Path(directory)
        feed = open_feed(source, stage)
        for day, candidates, aliases in route_batches(version, days, feed, pairs, routing):
            selected = [route for route in candidates if route["via"] in stations]
            itineraries = pd.DataFrame(itinerary_rows(day, (selected, version, aliases)))
            if itineraries.empty:
                raise ValueError(f"No scoped itineraries on {day}")
            raw, member = inputs[day]
            matching = (matching_candidates(day, selected), version, aliases)
            rows = (match_archive_day(day, (raw, member), matching) if member
                    else match_day(day.strftime("%Y%m%d"), raw, matching))
            history = transfer_frame(rows)
            if not history.transfer_id.is_unique or set(history.transfer_id) != set(itineraries.transfer_id):
                raise ValueError(f"Planned transfer identities and outcomes disagree on {day}")
            stem = day.isoformat()
            for name, table in (("itineraries", itineraries), ("history", history)):
                filename = f"{stem}-{name}.parquet"
                table.to_parquet(stage / filename, index=False)
                (stage / filename).replace(cache / filename)
            manifest = stage / f"{stem}.json"
            manifest.write_text(json.dumps(evidence[day], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            manifest.replace(cache / manifest.name)
            print(f"{day}: {len(itineraries):,} itineraries and {len(history):,} distinct historical transfers", flush=True)


def replay(config_path, gtfs_root, archive_root, cache, through=None, workers=3):
    plan = read_config(config_path)
    selection = select_ods(plan)
    pairs = [tuple(item[key] for key in ("origin", "destination")) for item in selection["ods"]]
    sources = replay_plan(plan, through)
    by_version = group_dates(sources)
    inputs, provenance = sources_for_days(sources, by_version, gtfs_root, archive_root)
    routing = json.loads(SCREENING_CONFIG.read_text(encoding="utf-8"))

    tracked = ("generalization/dataset_v2_replay.py", "generalization/od_schedule.py",
               "evaluation/screen_routing_ods.py", "evaluation/build_historical_transfer_sample.py",
               "routing/candidate_routes.py")
    code = {name: sha256(ROOT / "src" / name) for name in tracked}
    configuration = sha256(config_path)
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for version, days in by_version.items():
        pending = []
        for day in days:
            provenance[day].update(ods=[item["od_id"] for item in selection["ods"]], config_sha256=configuration,
                                   source_code_sha256=code, routing_config_sha256=sha256(SCREENING_CONFIG))
            manifest = cache / f"{day}.json"
            files = [cache / f"{day}-{name}.parquet" for name in ("itineraries", "history")]
            if (all(path.is_file() for path in files) and manifest.is_file()
                    and json.loads(manifest.read_text(encoding="utf-8")) == provenance[day]):
                continue
            manifest.unlink(missing_ok=True)
            pending.append(day)
        if pending:
            directory = gtfs_root / f"gtfs_fp2026_{version}"
            source = directory if directory.is_dir() else directory.with_suffix(".zip")
            jobs.append((version, pending, source, pairs, plan["stations"], routing, inputs, provenance, cache))
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for job in as_completed([pool.submit(replay_feed, *args) for args in jobs]):
                job.result()
    print(f"Dataset V2 checkpoints available for {len(inputs)} dates through {sources['end']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--gtfs-root", type=Path, default=GTFS)
    parser.add_argument("--archive-root", type=Path, default=NOVEMBER)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--through", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    replay(args.config, args.gtfs_root, args.archive_root, args.cache, args.through, args.workers)


if __name__ == "__main__":
    main()
