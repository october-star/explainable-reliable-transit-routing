"""Freeze the historical input and reconstruct the paired timing outcome."""

from hashlib import file_digest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FEATURES = ("planned_slack_seconds", "station")
TIMING_LABELS = {"feasible": 0, "insufficient_time": 1}
EVENTS = ("arrival", "departure")
KEYS = ("transfer_id", "service_date")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def gtfs_seconds(values):
    parts = values.str.extract(r"^(\d+):([0-5]\d):([0-5]\d)$")
    if parts.isna().any().any():
        raise ValueError("Invalid GTFS schedule time")
    return parts.astype("int64").mul([3600, 60, 1]).sum(axis=1)


def prepare_dataset(path, config):
    digest = sha256(path)
    if digest != config["dataset_sha256"]:
        raise ValueError(f"Historical dataset SHA-256 differs from the frozen V1 input: {digest}")

    columns = [*KEYS, *FEATURES, "origin", "destination", "matched", "label",
               "min_transfer_seconds", "realized_slack_seconds"]
    for event in EVENTS:
        columns.extend((f"planned_{event}", f"actual_{event}", f"{event}_match_status",
                        f"{event}_time_status", f"{event}_cancelled", f"{event}_not_stopping"))
    rows = pd.read_parquet(path, columns=columns)
    if (rows.transfer_id.isna().any() or not rows.transfer_id.is_unique
            or rows.label.value_counts().to_dict() != config["label_counts"]
            or set(rows.station) != set(config["stations"])
            or not rows.origin.eq("Biel/Bienne").all() or not rows.destination.eq("Luzern").all()):
        raise ValueError("Historical identity, label counts or corridor differ from the V1 specification")

    return validate_timing_labels(rows)


def validate_timing_labels(rows):
    """Reconstruct scheduled and realized slack for strict GTFS–IST pairs."""
    rows = rows.copy()
    rows["service_date"] = pd.to_datetime(rows.service_date, format="%Y%m%d", errors="raise")
    if rows.service_date.isna().any() or rows.planned_slack_seconds.isna().any():
        raise ValueError("Operating day and scheduled slack are required")
    planned = {event: gtfs_seconds(rows[f"planned_{event}"]) for event in EVENTS}
    slack = planned["departure"] - planned["arrival"] - rows.min_transfer_seconds
    if (rows.min_transfer_seconds.isna().any() or rows.min_transfer_seconds.lt(0).any()
            or not slack.eq(rows.planned_slack_seconds).all() or rows.planned_slack_seconds.lt(0).any()):
        raise ValueError("Scheduled slack failed reconstruction")

    rows["target"] = rows.label.map(TIMING_LABELS).astype("Int8")
    labelled = rows.target.notna()
    if not labelled.equals(rows.realized_slack_seconds.notna()) or not rows.loc[labelled, "matched"].all():
        raise ValueError("Timing labels require a strict matched pair and actual slack")
    for event in EVENTS:
        observed = rows.loc[labelled]
        if (not observed[f"{event}_match_status"].eq("exact").all()
                or not observed[f"{event}_time_status"].eq("REAL").all()
                or observed[f"{event}_cancelled"].any() or observed[f"{event}_not_stopping"].any()
                or observed[f"actual_{event}"].isna().any()):
            raise ValueError(f"Timing labels require usable REAL {event} times")
        actual = pd.to_datetime(observed[f"actual_{event}"], format="mixed", dayfirst=True)
        scheduled = observed.service_date + pd.to_timedelta(planned[event].loc[labelled], unit="s")
        rows[f"{event}_delay_seconds"] = (actual - scheduled).dt.total_seconds().astype("Int64")

    rows["net_transfer_delay_seconds"] = rows.arrival_delay_seconds - rows.departure_delay_seconds
    actual_slack = rows.planned_slack_seconds - rows.net_transfer_delay_seconds
    if (not actual_slack.equals(rows.realized_slack_seconds)
            or not actual_slack.loc[labelled].lt(0).astype("Int8").equals(rows.loc[labelled, "target"])):
        raise ValueError("Net delay, actual slack and target disagree")
    return rows.sort_values(["service_date", "transfer_id"]).reset_index(drop=True)


def split_dataset(rows, specification):
    expected_days = []
    splits = {}
    for name, spec in specification.items():
        days = pd.date_range(spec["start"], spec["end"], freq="D")
        current = rows[rows.service_date.isin(days)].copy()
        if set(current.service_date) != set(days):
            raise ValueError(f"Missing operating days in {name}")
        if current.target.count() != spec["labelled"] or current.target.sum() != spec["failures"]:
            raise ValueError(f"Unexpected labelled counts in {name}")
        expected_days.extend(days)
        splits[name] = current
    if (set(expected_days) != set(rows.service_date) or len(set(expected_days)) != len(expected_days)
            or any(right - left != pd.Timedelta(days=1) for left, right in zip(expected_days, expected_days[1:]))):
        raise ValueError("The splits must cover the input in chronological, non-overlapping days")
    return splits
