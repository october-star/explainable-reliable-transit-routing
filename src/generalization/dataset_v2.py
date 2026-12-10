"""Integrate and validate the frozen Dataset V2 evaluation tables."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.evaluation.build_historical_transfer_window import group_dates
from src.risk.prepare_dataset import ROOT, sha256, validate_timing_labels
from src.routing.candidate_routes import request_pools

from .dataset_v2_check import frozen_model, read_frozen_config, run_check
from .dataset_v2_metrics import LABELS, annotate_requests, audit_tables, predict_events
from .dataset_v2_replay import CACHE, CONFIG, read_config, replay_plan
from .dataset_v2_report import write_summary
from .dataset_v2_selection import select_ods
from .od_screening import overlap_table

DEFAULT_OUTPUT = ROOT / "dataset_v2"
TRANSFER_FIELDS = [
    "transfer_id", "service_date", "gtfs_feed_version", "station", "planned_slack_seconds", "min_transfer_seconds",
    "planned_arrival", "planned_departure", "incoming_trip_id", "outgoing_trip_id",
    "incoming_stop_sequence", "outgoing_stop_sequence",
]
OD_FIELDS = ["origin", "destination", "origin_departure", "destination_arrival"]
ITINERARY_FIELDS = [*TRANSFER_FIELDS, *OD_FIELDS, "route_id", "departure_seconds", "arrival_seconds"]
HISTORY_OD_FIELDS = [*OD_FIELDS, "origin_stop_sequence", "destination_stop_sequence"]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_for_days(values, external_start):
    return values.map(lambda day: "external_test" if day >= external_start else "reference_test")


def load_checkpoints(cache, config_path, sources, selection):
    by_date = {day: version for version, days in group_dates(sources).items() for day in days}
    config_digest = sha256(config_path)
    ids = [item["od_id"] for item in selection["ods"]]
    itineraries, history, provenance = [], [], []
    for day, version in sorted(by_date.items()):
        metadata = cache / f"{day}.json"
        if not metadata.is_file():
            raise FileNotFoundError(f"Missing Dataset V2 checkpoint for {day}. Run dataset_v2_replay first.")
        evidence = json.loads(metadata.read_text(encoding="utf-8"))
        if (evidence["config_sha256"] != config_digest or evidence["ods"] != ids
                or evidence["gtfs"]["version"] != version):
            raise ValueError(f"Checklist and replay provenance disagree for {day}")
        for file, frames in (("itineraries", itineraries), ("history", history)):
            frame = pd.read_parquet(cache / f"{day}-{file}.parquet")
            if (not frame.service_date.eq(day.strftime("%Y%m%d")).all()
                    or not frame.gtfs_feed_version.eq(version).all()):
                raise ValueError(f"Unexpected source date or GTFS version in {file} for {day}")
            frames.append(frame)
        provenance.append({"service_date": day.isoformat(), **evidence})
    return pd.concat(itineraries, ignore_index=True), pd.concat(history, ignore_index=True), provenance


def assemble_transfers(itineraries, history, artifact, plan, selection):
    if set(itineraries.columns) != set(ITINERARY_FIELDS):
        raise ValueError("Unexpected itinerary columns in the schedule-only replay")
    if not itineraries.route_id.is_unique or not history.transfer_id.is_unique:
        raise ValueError("An itinerary or historical transfer appears more than once")
    external = plan["external_test"]["start"].replace("-", "")
    itineraries = itineraries.assign(od_id=itineraries.origin + " → " + itineraries.destination,
                                     split=split_for_days(itineraries.service_date, external))
    ids = {item["od_id"] for item in selection["ods"]}
    if set(itineraries.od_id) != ids or not itineraries.station.isin(plan["stations"]).all():
        raise ValueError("The replay OD or station set disagrees with the frozen scope")
    scheduled = itineraries[TRANSFER_FIELDS + ["split"]].drop_duplicates()
    if scheduled.transfer_id.isna().any() or not scheduled.transfer_id.is_unique:
        raise ValueError("Shared transfer IDs must identify identical planned events")
    planned = predict_events(scheduled, artifact).sort_values(["service_date", "transfer_id"]).reset_index(drop=True)

    history = history.drop(columns=HISTORY_OD_FIELDS)
    history["label"] = history.label.replace({"not_stopping": "skipped_stop"})
    if not history.label.isin(LABELS).all():
        raise ValueError("Dataset V2 contains an unsupported historical label")
    history["split"] = split_for_days(history.service_date, external)
    history = history.sort_values(["service_date", "transfer_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(planned[TRANSFER_FIELDS + ["split"]], history[TRANSFER_FIELDS + ["split"]],
                                  check_dtype=False)
    validate_timing_labels(history)

    mapping = itineraries[["od_id", "transfer_id", "service_date", "split"]].drop_duplicates()
    mapping = mapping.sort_values(["od_id", "service_date", "transfer_id"]).reset_index(drop=True)
    return itineraries, planned, history, mapping


def make_candidate_tables(itineraries, planned, dates, grid):
    models = ["predicted_risk", "prediction_supported", "prediction_support_reason", "risk_model", "risk_model_version"]
    tagged = itineraries.merge(planned[["transfer_id", *models]], on="transfer_id", validate="many_to_one")
    requests, candidates = [], []
    for od, routes in tagged.groupby("od_id", sort=True):
        request, options = request_pools(routes, grid, service_dates=dates)
        for frame in (request, options):
            frame["request_id"] = od + ":" + frame.request_id
        if set(routes.split) != {"reference_test", "external_test"}:
            raise ValueError(f"{od} needs scheduled candidates in both evaluation periods")
        request["od_id"] = od
        request["origin"] = routes.origin.iloc[0]
        request["destination"] = routes.destination.iloc[0]
        requests.append(request)
        candidates.append(options)
    requests = pd.concat(requests, ignore_index=True)
    candidates = pd.concat(candidates, ignore_index=True)
    if (not requests.request_id.is_unique or candidates.duplicated(["request_id", "route_id"]).any()
            or set(candidates.transfer_id) != set(planned.transfer_id)):
        raise ValueError("Broken request, candidate or transfer identifiers")
    observed_counts = candidates.groupby("request_id").size()
    if not requests.candidate_count.eq(requests.request_id.map(observed_counts).fillna(0)).all():
        raise ValueError("Request candidate memberships disagree with their planned counts")
    if not candidates.prediction_supported.eq(candidates.predicted_risk.notna()).all():
        raise ValueError("Each candidate probability must agree with its support state")
    return annotate_requests(requests, candidates), candidates


def validate_disjoint(planned, original, risk):
    no_later_than = risk["splits"]["validation"]["end"].replace("-", "")
    previous = pd.read_parquet(original, columns=["service_date", "transfer_id", "label", "realized_slack_seconds"])
    trained = previous.loc[previous.service_date.le(no_later_than)]
    if set(planned.transfer_id) & set(trained.transfer_id) or planned.service_date.le(no_later_than).any():
        raise ValueError("A Dataset V2 evaluation event overlaps V1 training or validation")
    return previous.loc[previous.service_date.gt(no_later_than)]


def verify_reference(itineraries, history, reference, selection):
    original = selection["ods"][0]["od_id"]
    ids = set(itineraries.loc[itineraries.od_id.eq(original) & itineraries.split.eq("reference_test"), "transfer_id"])
    expected = set(reference.transfer_id)
    if ids != expected:
        raise ValueError("The original OD reference transfer IDs changed")
    columns = ["transfer_id", "service_date", "label", "realized_slack_seconds"]
    actual = history.loc[history.transfer_id.isin(ids), columns].sort_values("transfer_id").reset_index(drop=True)
    expected = reference[columns].sort_values("transfer_id").reset_index(drop=True)
    expected["label"] = expected.label.replace({"not_stopping": "skipped_stop"})
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    return len(actual)


def digest_tables(stage, names):
    return {name: {"sha256": sha256(stage / name), "size_bytes": (stage / name).stat().st_size} for name in names}


def build(config_path, cache, output):
    plan = read_config(config_path)
    selection = select_ods(plan)
    sources = replay_plan(plan)
    itineraries, history, provenance = load_checkpoints(cache, config_path, sources, selection)
    configs = sources["frozen_files"]
    numeric = read_frozen_config("configs/numeric_model_v1.yaml", configs)
    risk = read_frozen_config("configs/risk_model_v1.yaml", configs)
    artifact = frozen_model(numeric["risk_artifact"], numeric["risk_artifact_sha256"])
    if artifact["selected_variant"] != "M2b":
        raise ValueError("Expected the frozen M2b model")
    original = ROOT / numeric["history"]
    if sha256(original) != numeric["history_sha256"] or artifact["dataset_sha256"] != numeric["history_sha256"]:
        raise ValueError("The frozen V1 training provenance changed")
    itineraries, planned, history, mapping = assemble_transfers(itineraries, history, artifact, plan, selection)
    reference = validate_disjoint(planned, original, risk)
    reference_count = verify_reference(itineraries, history, reference, selection)

    dates = [item["service_date"].replace("-", "") for item in provenance]
    print(f"Building request memberships for {len(selection['ods'])} ODs across {len(dates)} dates", flush=True)
    requests, candidates = make_candidate_tables(itineraries, planned, dates, numeric["request_grid"])
    requests["split"] = split_for_days(requests.service_date, plan["external_test"]["start"].replace("-", ""))
    ids = [item["od_id"] for item in selection["ods"]]
    coverage, labels = audit_tables(planned, history, mapping, requests, ids, plan["stations"])
    selection["evaluation_overlap"] = json.loads(overlap_table(
        ids, {od: mapping.loc[mapping.od_id.eq(od)] for od in ids},
    ).to_json(orient="records", double_precision=15))
    counts = risk["splits"]["train"]
    m0 = counts["failures"] / counts["labelled"]
    frozen_test = ROOT / "results/risk_estimation/test_predictions.parquet"
    saved_m0 = pd.read_parquet(frozen_test, columns=["M0_risk"]).M0_risk.dropna().unique()
    if len(saved_m0) != 1 or m0 != saved_m0[0]:
        raise ValueError("M0 training prevalence differs from the frozen V1 probabilities")

    models = {"M2b": {"path": numeric["risk_artifact"], "sha256": numeric["risk_artifact_sha256"],
                      "version": artifact["version"], "support_seconds": artifact["support_seconds"]},
              "M0": {"probability": m0, "training_events": counts["labelled"],
                     "training_shortfalls": counts["failures"], "verified_against": str(frozen_test.relative_to(ROOT)),
                     "verified_against_sha256": sha256(frozen_test)}}
    data = {"requests.parquet": requests, "candidate_routes.parquet": candidates, "planned_transfers.parquet": planned,
            "historical_transfers.parquet": history, "od_transfer_mapping.parquet": mapping}
    report_files = {"prediction_support_summary.csv": coverage, "label_distribution.csv": labels}
    integration_files = ("dataset_v2.py", "dataset_v2_selection.py", "dataset_v2_metrics.py",
                         "dataset_v2_check.py", "dataset_v2_report.py")
    manifest = {
        "version": plan["version"], "config_sha256": sha256(config_path), "ods": selection["ods"], "models": models,
        "evaluation_periods": {name: plan[name] for name in ("reference_test", "external_test")},
        "training_and_validation": {"source": numeric["history"], "sha256": numeric["history_sha256"],
                                    **{name: risk["splits"][name] for name in ("train", "validation")}},
        "frozen_config_sha256": configs, "inputs": provenance, "request_grid": numeric["request_grid"],
        "integration_code_sha256": {
            name: sha256(Path(__file__).with_name(name)) for name in integration_files
        },
        "candidate_columns": candidates.columns.tolist(), "historical_labels": list(LABELS),
        "reference_events_reproduced": reference_count, "training_validation_overlap": 0,
        "table_rows": {name: len(table) for name, table in data.items()},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / output.name
        stage.mkdir()
        for name, table in data.items():
            table.to_parquet(stage / name, index=False)
        for name, table in report_files.items():
            table.to_csv(stage / name, index=False)
        write_json(stage / "selected_od_pairs.json", selection)
        manifest["files"] = digest_tables(stage, [*data, *report_files, "selected_od_pairs.json"])
        write_json(stage / "dataset_manifest.json", manifest)
        print("Running frozen risk, Numeric and Fuzzy checks on the exported tables", flush=True)
        manifest["checks"] = {model: run_check(stage, model) for model in ("risk", "numeric", "fuzzy")}
        write_summary(stage, manifest, selection, coverage, labels)
        manifest["files"].update(digest_tables(stage, ["dataset_v2_summary.md"]))
        write_json(stage / "dataset_manifest.json", manifest)
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    build(args.config, args.cache, args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
