"""Replay frozen Experiment D date/OD cells using the historical GTFS–IST pipeline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.evaluation.build_historical_transfer_sample import GTFS, match_day, transfer_frame
from src.evaluation.build_historical_transfer_window import (
    SCREENING_CONFIG, archive_inputs, group_dates, match_archive_day, schedule_feed,
)
from src.risk.prepare_dataset import ROOT, sha256
from src.routing.candidate_routes import itinerary_rows

DEFAULT_PLAN = ROOT / "experiments/configs/dataset_generalization_v1.json"
DEFAULT_REPLAY = GTFS / "experiment_d_replay"
GTFS_CATALOG = "https://data.opentransportdata.swiss/dataset/timetable-2026-gtfs2020/resource"
IST_CATALOG = "https://data.opentransportdata.swiss/dataset/ist-daten-v2/resource"


def read_plan(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    for source, expected in plan["frozen_files"].items():
        if sha256(ROOT / source) != expected:
            raise ValueError(f"Frozen Experiment D input changed: {source}")
    return plan


def date_groups(plan, through):
    groups = plan["groups"]
    start = min(group["start"] for group in groups.values())
    end = max(group["end"] for group in groups.values())
    through = through or end
    if not min(group["end"] for group in groups.values()) <= through <= end:
        raise ValueError(f"Replay cutoff must include the full reference week and end by {end}")
    return group_dates({**plan, "start": start, "end": through})


def sources_for_days(plan, grouped, gtfs_root, archive_root):
    versions = {version: (published, resource) for version, published, resource in plan["gtfs_publications"]}
    archives = {"2026-11": plan["ist_november_archive"]}
    days = sorted(day for batch in grouped.values() for day in batch)
    november = [day for day in days if day.month == 11]
    archive_sources = archive_inputs(november, {"ist_archives": archives}, archive_root)
    gtfs_sources, daily_sources = {}, {}
    missing = []
    for version, batch in grouped.items():
        archive = gtfs_root / f"gtfs_fp2026_{version}.zip"
        extracted = archive.with_suffix("")
        if not archive.is_file() and not extracted.is_dir():
            missing.append(f"{archive.name} ({GTFS_CATALOG}/{versions[version][1]})")
            continue
        if extracted.is_dir():
            files = {file.name: sha256(file) for file in sorted(extracted.glob("*.txt"))}
        else:
            files = {archive.name: sha256(archive)}
        published, resource = versions[version]
        for day in batch:
            gtfs_sources[day] = {"version": version, "published_at": published,
                                 "source": f"{GTFS_CATALOG}/{resource}", "sha256": files}
    for day in days:
        if day in archive_sources:
            continue
        path = gtfs_root / "istdaten" / f"{day:%Y-%m-%d}_istdaten.csv"
        url = f"{IST_CATALOG}/{plan['ist_daily_resources'][day.isoformat()]}"
        if not path.is_file():
            missing.append(f"{path.name} ({url})")
        else:
            daily_sources[day] = path, url
    if missing:
        raise FileNotFoundError("Missing Experiment D inputs:\n" + "\n".join(missing))

    archive_path, _ = archive_sources[november[0]]
    archive_digest = sha256(archive_path)
    inputs, provenance = {}, {}
    for day in days:
        if day in archive_sources:
            path, member = archive_sources[day]
            inputs[day] = path, member
            ist = {"source": plan["ist_november_archive"], "member": member, "sha256": archive_digest}
        else:
            path, url = daily_sources[day]
            inputs[day] = path, None
            ist = {"source": url, "member": path.name, "sha256": sha256(path)}
        provenance[day] = {"gtfs": gtfs_sources[day], "ist": ist}
    return inputs, provenance


def replay_day(day, schedule, source, provenance, output):
    candidates = list(itinerary_rows(day, schedule))
    path, member = source
    if member is None:
        rows = match_day(day.strftime("%Y%m%d"), path, schedule)
    else:
        rows = match_archive_day(day, source, schedule)
    matches = transfer_frame(rows)
    if set(matches.transfer_id) != {candidate["transfer_id"] for candidate in candidates}:
        raise ValueError(f"Schedule and history have different transfer identities for {day}")
    stem = day.isoformat()
    with TemporaryDirectory(dir=output) as directory:
        temporary = Path(directory)
        for kind, table in (("itineraries", pd.DataFrame(candidates)), ("history", matches)):
            filename = f"{stem}-{kind}.parquet"
            table.to_parquet(temporary / filename, index=False)
            (temporary / filename).replace(output / filename)
        (temporary / f"{stem}.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        (temporary / f"{stem}.json").replace(output / f"{stem}.json")
    print(f"{day}: {len(candidates)} itineraries; {len(matches)} OD-event records", flush=True)


def replay(plan_path, output, gtfs_root, archive_root, through=None, workers=3):
    plan = read_plan(plan_path)
    grouped = date_groups(plan, through)
    inputs, provenance = sources_for_days(plan, grouped, gtfs_root, archive_root)
    config = json.loads(SCREENING_CONFIG.read_text(encoding="utf-8"))
    origins = tuple(sorted({spec["origin"] for spec in plan["groups"].values()}))
    replay_files = [Path(__file__), *(ROOT / name for name in (
        "src/evaluation/build_historical_transfer_sample.py",
        "src/evaluation/build_historical_transfer_window.py",
        "src/evaluation/screen_routing_ods.py",
        "src/routing/candidate_routes.py",
    ))]
    code = {str(path.relative_to(ROOT)): sha256(path) for path in replay_files}
    output.mkdir(parents=True, exist_ok=True)
    for day, info in provenance.items():
        info.update(plan_sha256=sha256(plan_path), replay_code=code)
    pending = {}
    for version, batch in grouped.items():
        for day in batch:
            date_file = output / f"{day.isoformat()}.json"
            present = all((output / f"{day.isoformat()}-{kind}.parquet").is_file()
                          for kind in ("history", "itineraries"))
            if present and date_file.is_file() and json.loads(date_file.read_text()) == provenance[day]:
                continue
            date_file.unlink(missing_ok=True)
            pending.setdefault(version, []).append(day)
    if not pending:
        print(f"All {len(inputs)} operating days already replayed", flush=True)
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as schedulers,             ProcessPoolExecutor(max_workers=workers) as matchers:
        schedules = [schedulers.submit(schedule_feed, version, gtfs_root, dates, config,
                                      origins, plan["destination"]) for version, dates in pending.items()]
        matches = []
        for job in as_completed(schedules):
            for day, schedule in job.result().items():
                matches.append(matchers.submit(replay_day, day, schedule, inputs[day], provenance[day], output))
        for job in as_completed(matches):
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--gtfs-root", type=Path, default=GTFS)
    parser.add_argument("--archive-root", type=Path, default=GTFS / "window_20261012_20261122")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--through", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    replay(args.plan, args.output, args.gtfs_root, args.archive_root, args.through, args.workers)


if __name__ == "__main__":
    main()
