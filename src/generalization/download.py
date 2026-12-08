"""Fetch the Experiment D public GTFS and daily IST inputs with resumable HTTP ranges."""

import argparse
import hashlib
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.evaluation.build_historical_transfer_sample import GTFS

from .replay import DEFAULT_PLAN, date_groups, read_plan

CATALOG = "https://data.opentransportdata.swiss/dataset"
GTFS_DATASET = "3d2c18f9-9ef1-463f-a249-5c67604efd74"
IST_DATASET = "2091d9b2-8012-4d70-bf90-214ee6a9b458"
CHUNK_SIZE = 8 * 1024**2


def download_url(dataset, resource, name):
    return f"{CATALOG}/{dataset}/resource/{resource}/download/{name}"


def range_response(url, start, end, directory):
    with TemporaryDirectory(dir=directory) as folder:
        target = Path(folder) / "response"
        headers = Path(folder) / "headers"
        result = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location",
             "--connect-timeout", "15", "--max-time", "300", "--range", f"{start}-{end}",
             "--dump-header", str(headers), "--output", str(target), url],
            capture_output=True, text=True,
        )
        metadata = headers.read_text(encoding="iso-8859-1") if headers.exists() else ""
        ranges = re.findall(r"^content-range: bytes (\d+)-(\d+)/(\d+)", metadata, re.I | re.M)
        tags = re.findall(r'^etag: *("[^"]+")', metadata, re.I | re.M)
        if not ranges or not tags or not target.is_file():
            message = result.stderr.strip() or "no verified partial response"
            raise OSError(message)
        lo, hi, total = map(int, ranges[-1])
        length = target.stat().st_size
        if (lo, hi) != (start, end) or not 0 < length <= end - start + 1:
            raise OSError(f"Unexpected byte range {lo}-{hi}/{total} or response size {length}")
        if result.returncode not in (0, 18, 28, 56):
            raise OSError(result.stderr.strip())
        return total, tags[-1], target.read_bytes()


def write_part(url, size, tag, directory, bounds):
    start, end = bounds
    target = directory / f"{start:012d}.part"
    retries = 0
    while retries < 4:
        current = target.stat().st_size if target.is_file() else 0
        if current == end - start + 1:
            return target
        if current > end - start + 1:
            raise OSError(f"Saved part exceeds the requested length: {target}")
        try:
            total, current_tag, content = range_response(url, start + current, end, directory)
        except OSError:
            retries += 1
            if retries == 4:
                raise
            continue
        if (total, current_tag) != (size, tag):
            raise OSError("The official file version changed during download")
        with target.open("ab") as output:
            output.write(content)
        retries = 0
    raise AssertionError("Unreachable retry state")


def fetch(destination, url, cache, workers, prefix=None):
    if destination.is_file():
        return
    size, tag, first_byte = range_response(url, 0, 0, cache)
    key = hashlib.sha256((url + "\n" + tag).encode()).hexdigest()[:20]
    directory = cache / f"{destination.name}.{key}"
    directory.mkdir(exist_ok=True)
    parts = [(start, min(start + CHUNK_SIZE, size) - 1) for start in range(0, size, CHUNK_SIZE)]
    if prefix is not None and prefix.is_file():
        # Reuse a stopped download of the same GTFS file after testing the source
        # at three offsets. The complete assembled ZIP is CRC-checked below.
        prefix_size = prefix.stat().st_size
        if destination.suffix != ".zip" or not 0 < prefix_size < size:
            raise ValueError("A local prefix must be a partial copy of the requested GTFS ZIP")
        with prefix.open("rb") as source:
            if first_byte != source.read(1):
                raise OSError("The local GTFS prefix differs from the official file")
            for offset in (prefix_size // 2, prefix_size - min(65_536, prefix_size)):
                end = min(offset + 65_535, prefix_size - 1)
                checked_size, checked_tag, block = range_response(url, offset, end, cache)
                source.seek(offset)
                if (size, tag) != (checked_size, checked_tag) or source.read(end - offset + 1) != block:
                    raise OSError("The local GTFS prefix differs from the official file")
            for start, end in parts:
                if end >= prefix_size:
                    break
                target = directory / f"{start:012d}.part"
                if not target.exists():
                    source.seek(start)
                    target.write_bytes(source.read(end - start + 1))
    print(f"{destination.name}: {len(parts)} ranges, {size:,} bytes", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(write_part, url, size, tag, directory, bounds) for bounds in parts]
        chunks = [item.result() for item in pending]
    target = directory / "assembled"
    with target.open("wb") as output:
        for chunk in chunks:
            with chunk.open("rb") as piece:
                shutil.copyfileobj(piece, output, 1024**2)
    if target.stat().st_size != size:
        raise OSError(f"Unexpected assembled length for {destination.name}")
    if destination.suffix == ".zip":
        with ZipFile(target) as archive:
            if "feed_info.txt" not in archive.namelist() or archive.testzip() is not None:
                raise OSError(f"GTFS ZIP failed validation: {destination.name}")
    else:
        with target.open("rb") as source:
            if b"BETRIEBSTAG" not in source.readline():
                raise OSError(f"Unexpected IST CSV header: {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    target.replace(destination)
    for chunk in chunks:
        chunk.unlink()
    print(f"Downloaded and validated {destination.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--gtfs-root", type=Path, default=GTFS)
    parser.add_argument("--from-date", type=date.fromisoformat,
                        help="Fetch resources for operating dates on or after this date")
    parser.add_argument("--through", type=date.fromisoformat,
                        help="Only fetch resources required through this operating date")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--gtfs-prefix", type=Path, help="Existing partial copy of the 20261121 GTFS ZIP")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.from_date and args.through and args.from_date > args.through:
        parser.error("--from-date must not follow --through")
    plan = read_plan(args.plan)
    grouped = date_groups(plan, args.through.isoformat() if args.through else None)
    if args.from_date:
        grouped = {version: [day for day in days if day >= args.from_date]
                   for version, days in grouped.items()}
    cache = args.gtfs_root / "experiment_d_ranges"
    cache.mkdir(parents=True, exist_ok=True)
    for version, _, resource in plan["gtfs_publications"]:
        if grouped.get(version):
            name = f"gtfs_fp2026_{version}.zip"
            prefix = args.gtfs_prefix if version == "20261121" else None
            fetch(args.gtfs_root / name, download_url(GTFS_DATASET, resource, name), cache, args.workers, prefix)
    days = {day.isoformat() for group in grouped.values() for day in group}
    for day, resource in plan["ist_daily_resources"].items():
        if day in days:
            name = f"{day}_istdaten.csv"
            fetch(args.gtfs_root / "istdaten" / name, download_url(IST_DATASET, resource, name), cache, args.workers)


if __name__ == "__main__":
    main()
