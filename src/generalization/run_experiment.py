"""Run Experiment D using the completed schedule and IST replay partitions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from src.risk.prepare_dataset import ROOT, sha256
from src.scoring.run_experiment import frozen_input, predict_itineraries, write_json

from .replay import DEFAULT_PLAN, DEFAULT_REPLAY, date_groups, read_plan
from .report import collect_cases, write_report
from .risk import annotate_overlap, compare_od_skill, evaluate_risk, frozen_variants
from .routing import evaluate_routing

DEFAULT_OUTPUT = ROOT / "results/dataset_generalization"


def load_replay(directory, expected, plan_path):
    provenance, frames = [], {"itineraries": [], "history": []}
    plan_hash = sha256(plan_path)
    for day, version in sorted(expected.items()):
        manifest_path = directory / f"{day}.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{day} is missing from the replay. Run src.generalization.replay first.")
        manifest = json.loads(manifest_path.read_text())
        if manifest["plan_sha256"] != plan_hash or manifest["gtfs"]["version"] != version:
            raise ValueError(f"{day} was replayed with a different plan or GTFS version")
        provenance.append({"service_date": day.isoformat(), **manifest})
        for kind in frames:
            data = pd.read_parquet(directory / f"{day}-{kind}.parquet")
            if not data.service_date.eq(day.strftime("%Y%m%d")).all() or not data.gtfs_feed_version.eq(version).all():
                raise ValueError(f"{day} {kind} has unexpected dates or GTFS versions")
            frames[kind].append(data)
    return pd.concat(frames["itineraries"], ignore_index=True), pd.concat(frames["history"], ignore_index=True), provenance


def verify_reference(predictions, routing, settings):
    risk = "results/risk_estimation/test_predictions.parquet"
    actual = predictions.drop(columns="event_overlap").sort_values("transfer_id").reset_index(drop=True)
    expected = pd.read_parquet(ROOT / risk).sort_values("transfer_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, atol=1e-14, rtol=0)
    scoring = "results/fuzzy_scoring/recommendations.parquet"
    cols = ["request_id", "policy", "route_id", "observed_label", "coverage_status"]
    choices = routing["recommendations"][cols].copy()
    choices["request_id"] = choices.request_id.str.removeprefix("D-E1:")
    keys = ["request_id", "policy"]
    original = pd.read_parquet(ROOT / scoring, columns=cols)
    pd.testing.assert_frame_equal(choices.sort_values(keys).reset_index(drop=True),
                                  original.sort_values(keys).reset_index(drop=True), check_dtype=False)
    if len(routing["requests"]) != settings["expected_test"]["requests"]:
        raise AssertionError("D-E1 request grid differs from the V1 test grid")
    if len(routing["case_candidates"]) != settings["expected_test"]["candidates"]:
        raise AssertionError("D-E1 candidate memberships differ from V1")
    return {"matched": True, "n_events": len(actual), "n_recommendations": len(choices),
            "n_requests": len(routing["requests"]), "n_candidate_memberships": len(routing["case_candidates"])}


def run(plan_path, replay_root, output, through):
    plan = read_plan(plan_path)
    expected = {day: version for version, days in date_groups(plan, through).items() for day in days}
    cutoff = max(expected).isoformat()
    numeric = yaml.safe_load((ROOT / "configs/numeric_model_v1.yaml").read_text())
    fuzzy = yaml.safe_load((ROOT / "configs/fuzzy_model_v1.yaml").read_text())
    risk = yaml.safe_load((ROOT / "configs/risk_model_v1.yaml").read_text())
    artifact = json.loads(frozen_input(numeric, "risk_artifact").read_text())
    variants = frozen_variants(risk, artifact)
    itineraries, history, provenance = load_replay(replay_root, expected, plan_path)
    history = annotate_overlap(history)
    training = pd.read_parquet(frozen_input(numeric, "history"), columns=["transfer_id", "service_date"])
    training = training.loc[training.service_date.le(risk["splits"]["validation"]["end"].replace("-", ""))]
    if set(history.transfer_id) & set(training.transfer_id):
        raise ValueError("Experiment D contains an event from training or validation")
    itineraries = predict_itineraries(itineraries, artifact)

    tables, available, checks, cases = {}, {}, {}, []
    for group in ("D-E1", "D-E2", "D-E4", "D-E3"):
        spec = plan["groups"][group]
        end = min(cutoff, spec["end"])
        if end < spec["start"]:
            continue
        days = pd.date_range(spec["start"], end).strftime("%Y%m%d")
        available[group] = {**spec, "observed_end": end, "n_days": len(days)}
        batch = itineraries.loc[itineraries.origin.eq(spec["origin"]) & itineraries.service_date.isin(days)]
        events = history.loc[history.origin.eq(spec["origin"]) & history.service_date.isin(days)]
        print(f"{group}: evaluating {len(days)} days and {len(events)} scheduled events", flush=True)
        performance, calibration, audit, predictions = evaluate_risk(events, variants, artifact["support_seconds"], risk)
        routing = evaluate_routing(group, batch, events, days, numeric, fuzzy, risk["bootstrap"])
        if group == "D-E1":
            checks["reference_reproduction"] = verify_reference(predictions, routing, fuzzy)
            print(f"{group}: reproduces the V1 risks and request recommendations", flush=True)
        checks[group] = routing.pop("diagnostics")
        case_candidates = routing.pop("case_candidates")
        if group in ("D-E2", "D-E4"):
            cases.extend(collect_cases(group, case_candidates, events, routing, plan["case_thresholds"]))
        for name, table in {"risk_model_comparison": performance, "calibration": calibration,
                            "diversity_audit": audit, "risk_predictions": predictions, **routing}.items():
            if not table.empty:
                tables.setdefault(name, []).append(table.assign(group=group, origin=spec["origin"]))

    together = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    together["spatial_evaluation"] = compare_od_skill(together["risk_predictions"], risk["bootstrap"])
    comparison = together["risk_model_comparison"]
    together["temporal_evaluation"] = comparison.loc[
        comparison.group.isin(["D-E1", "D-E2"]) & comparison.axis.eq("all")
    ]
    summary = {
        "version": plan["version"], "plan_sha256": sha256(plan_path), "observed_through": cutoff,
        "complete": all(key in available and available[key]["observed_end"] == spec["end"]
                        for key, spec in plan["groups"].items()),
        "groups": available, "frozen_files": plan["frozen_files"],
        "case_thresholds": plan["case_thresholds"],
        "risk_artifact_sha256": numeric["risk_artifact_sha256"], "bootstrap": risk["bootstrap"],
        "unique_transfers_all_ods_and_days": int(history.transfer_id.nunique()),
        "shared_transfers_all_ods_and_days": int(history.loc[history.event_overlap.eq("shared"), "transfer_id"].nunique()),
        "checks": checks, "inputs": provenance,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / output.name
        staged.mkdir()
        parquet = {"budget_pairs", "risk_predictions", "recommendations", "requests", "anchor_switches"}
        for name, table in together.items():
            if name in parquet:
                table.to_parquet(staged / f"{name}.parquet", index=False)
            else:
                table.to_csv(staged / f"{name}.csv", index=False)
        history.to_parquet(staged / "historical_transfers.parquet", index=False)
        write_json(staged / "dataset_summary.json", summary)
        write_report(staged, summary, together, cases)
        staged.rename(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--through", help="Explicit earlier cutoff for a preliminary report")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    run(args.plan, args.replay, args.output, args.through)


if __name__ == "__main__":
    main()
