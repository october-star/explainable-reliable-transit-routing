"""Replay GTFS request pools and evaluate frozen Numeric Route Scoring V1."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.evaluation.build_historical_transfer_sample import GTFS
from src.risk.predict import predict_from_artifact
from src.risk.prepare_dataset import ROOT, sha256
from src.routing.candidate_routes import build_itineraries, request_pools

from . import figures
from .evaluate import attach_history, choose_all, compare_policies, preference_response, ratio
from .numeric_model import numeric_route_cost, score_request, sensitivity_choices


DEFAULT_CONFIG = ROOT / "configs/numeric_model_v1.yaml"
DEFAULT_OUTPUT = ROOT / "results/numeric_scoring"


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def frozen_input(config, key):
    path = ROOT / config[key]
    if sha256(path) != config[key + "_sha256"]:
        raise ValueError(f"Frozen input SHA-256 disagrees with config: {path}")
    return path


def predict_itineraries(itineraries, artifact):
    predictions = [
        predict_from_artifact(artifact, row.planned_slack_seconds, row.station)
        for row in itineraries.itertuples(index=False)
    ]
    return itineraries.assign(
        predicted_risk=[p["predicted_risk"] for p in predictions],
        predicted_reliability=[p["predicted_reliability"] for p in predictions],
        prediction_supported=[p["prediction_supported"] for p in predictions],
        risk_fallback_used=[p["fallback_used"] for p in predictions],
        risk_model=artifact["selected_variant"], risk_model_version=artifact["version"],
    )


def case_experiment(config, artifact, lambdas):
    source = json.loads((ROOT / config["route_cases"]).read_text(encoding="utf-8"))
    routes = []
    for case in source["routes"]:
        current = predict_from_artifact(artifact, case["scheduled_slack_seconds"], case["transfer_station"])
        if current["predicted_risk"] != case["predicted_risk"]:
            raise ValueError("The frozen artifact no longer reproduces the A/B case probabilities")
        routes.append(dict(
            route_id=case["route"], travel_time_minutes=case["travel_time_minutes"],
            planned_slack_seconds=current["scheduled_slack_seconds"], station=current["transfer_station"],
            predicted_risk=current["predicted_risk"], prediction_supported=current["prediction_supported"],
            predicted_reliability=current["predicted_reliability"],
        ))
    a, b = routes
    risk_gap_pp = 100 * (a["predicted_risk"] - b["predicted_risk"])
    time_gap = b["travel_time_minutes"] - a["travel_time_minutes"]
    switch = time_gap / risk_gap_pp if risk_gap_pp else None
    profiles, tolerance = config["preference_profiles"], config["cost_tie_tolerance_minutes"]
    picks, scores, dominated, _ = score_request(routes, profiles, tolerance)
    profile_rows = []
    for pick in picks[2:]:
        name = pick["policy"].removeprefix("N1_")
        costs = {r["route_id"]: r["numeric_cost"] for r in scores if r["preference_profile"] == name}
        profile_rows.append(dict(profile=name, preference_lambda=profiles[name], costs=costs,
                                 recommendation=pick["route"]["route_id"], cost_gap_b_minus_a=costs["B"] - costs["A"]))
    case_choices = sensitivity_choices(routes, lambdas, tolerance)
    sweep = pd.DataFrame({
        "preference_lambda": lambdas,
        "route_A_risk_pp": a["predicted_risk"] * 100, "route_B_risk_pp": b["predicted_risk"] * 100,
        "route_A_cost": [numeric_route_cost(a["travel_time_minutes"], a["predicted_risk"], w) for w in lambdas],
        "route_B_cost": [numeric_route_cost(b["travel_time_minutes"], b["predicted_risk"], w) for w in lambdas],
        "case_recommendation": [r["route_id"] for r in case_choices],
    })
    return {
        "source": source["source"], "source_section": source["source_section"],
        "routes": routes, "profiles": profile_rows, "break_even_lambda": switch,
        "time_gap_minutes": time_gap, "risk_gap_pp": risk_gap_pp, "pareto_dominated": dominated,
        "b0_recommendation": picks[0]["route"]["route_id"], "b1_recommendation": picks[1]["route"]["route_id"],
    }, sweep


def run(output, config_path, itineraries=None):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    risk_path, history_path = frozen_input(config, "risk_artifact"), frozen_input(config, "history")
    artifact = json.loads(risk_path.read_text(encoding="utf-8"))
    if artifact["selected_variant"] != config["risk_variant"] or artifact["dataset_sha256"] != config["history_sha256"]:
        raise ValueError("Scoring requires the frozen M2b artifact and its historical dataset")
    if itineraries is None:
        itineraries = build_itineraries(config["test_start"], config["test_end"], GTFS)
    expected_days = pd.date_range(config["test_start"], config["test_end"]).strftime("%Y%m%d")
    if set(itineraries.service_date) != set(expected_days):
        raise ValueError("Schedule data must cover every requested test day")
    itineraries = predict_itineraries(itineraries, artifact)
    requests, candidates = request_pools(itineraries, config["request_grid"])
    grid = config["sensitivity"]
    steps = round((grid["stop"] - grid["start"]) / grid["step"])
    lambdas = np.linspace(grid["start"], grid["stop"], steps + 1)
    scores, picks, coverage, sweep, monotonicity = choose_all(
        requests, candidates, config["preference_profiles"], lambdas, config["cost_tie_tolerance_minutes"])
    # Outcomes enter only after all policies, Pareto decisions and sensitivity picks are fixed.
    picks, linkage = attach_history(itineraries, picks, pd.read_parquet(history_path))
    comparison, shared_observed = compare_policies(picks, coverage)
    response = preference_response(picks)
    case, case_sweep = case_experiment(config, artifact, lambdas)
    sensitivity = sweep.merge(case_sweep, on="preference_lambda", validate="one_to_one")

    by_status = {name: int(coverage.coverage_status.eq(name).sum())
                 for name in ("full", "partial", "none", "no_candidates")}
    need_fallback = by_status["none"]
    balanced = picks[picks.policy.eq("N1_balanced")]
    applied_fallback = int(balanced.fallback_used.sum())
    if applied_fallback != need_fallback:
        raise AssertionError("A request requiring fallback must receive the fastest eligible route")
    if any(monotonicity.values()):
        raise AssertionError("Increasing lambda unexpectedly worsened the time–risk trade-off")
    profiles = picks[picks.policy.isin(["N1_time_first", "N1_reliability_first"])]
    responsive = profiles.pivot(index="request_id", columns="policy", values="route_id").dropna()
    changed_ids = responsive.index[responsive.N1_time_first.ne(responsive.N1_reliability_first)]
    frontier_examples = coverage.loc[coverage.nondominated_count.ge(2), "request_id"]
    example = changed_ids[0] if len(changed_ids) else frontier_examples.iloc[0] if len(frontier_examples) else requests.request_id.iloc[0]
    report = {
        "version": config["version"], "config_sha256": sha256(config_path), "risk_model": artifact["selected_variant"],
        "risk_artifact_sha256": config["risk_artifact_sha256"], "history_sha256": config["history_sha256"],
        "service_days": len(expected_days), "gtfs_versions": {
            day: str(group.gtfs_feed_version.iloc[0]) for day, group in itineraries.groupby("service_date")
        },
        "request_count": len(requests), "request_grid": config["request_grid"],
        "candidate_memberships": len(candidates), "eligible_memberships": int(coverage.eligible_count.sum()),
        "risk_supported_memberships": int(coverage.supported_count.sum()),
        "candidate_prediction_coverage": ratio(int(coverage.supported_count.sum()), int(coverage.eligible_count.sum())),
        "distinct_itineraries_with_request": int(candidates.route_id.nunique()),
        "request_coverage_counts": by_status, "fallback_needed": need_fallback, "fallback_provided": applied_fallback,
        "fallback_coverage": ratio(applied_fallback, need_fallback), "shared_observed_requests": shared_observed,
        "preference_responsiveness": response, "sensitivity_monotonicity": monotonicity,
        "historical_linkage": linkage, "pareto_plot_request": example, "route_case_break_even_lambda": case["break_even_lambda"],
    }
    plot_dir = output / "figures"
    plot_dir.mkdir(parents=True)
    candidates.to_parquet(output / "candidate_routes.parquet", index=False)
    coverage.to_parquet(output / "requests.parquet", index=False)
    scores.to_parquet(output / "route_scores.parquet", index=False)
    picks.to_parquet(output / "recommendations.parquet", index=False)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_analysis.csv", index=False)
    write_json(output / "route_case_results.json", case)
    write_json(output / "evaluation_summary.json", report)
    figures.pareto_frontier(candidates, scores, example, plot_dir / "pareto_frontier.png")
    figures.preference_sensitivity(case, sensitivity, plot_dir / "preference_sensitivity.png")
    figures.time_risk_tradeoff(sensitivity, comparison, config["preference_profiles"], plot_dir / "time_risk_tradeoff.png")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New results directory")
    parser.add_argument("--dataset-v2", type=Path, help="Check Numeric input and post-ranking linkage on Dataset V2")
    args = parser.parse_args()
    if args.dataset_v2:
        from src.generalization.dataset_v2_check import print_check

        print_check(args.dataset_v2, "numeric")
        return
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".numeric-run-", dir=args.output.parent) as directory:
        staging = Path(directory) / "results"
        report = run(staging, args.config)
        staging.rename(args.output)
    print(f"Evaluated {report['request_count']:,} requests and {report['candidate_memberships']:,} candidates")
    print(args.output)


if __name__ == "__main__":
    main()
