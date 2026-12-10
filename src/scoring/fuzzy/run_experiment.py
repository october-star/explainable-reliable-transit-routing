"""Validate Sugeno V1 and evaluate the frozen Numeric V1 candidate pool."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.risk.prepare_dataset import ROOT, sha256
from src.routing.candidate_routes import build_itineraries, request_pools
from src.scoring.evaluate import OBSERVABLE, attach_history, compare_policies, preference_response, ratio
from src.scoring.run_experiment import frozen_input, predict_itineraries, write_json

from . import figures
from .experiments import (boundary_diagnostics, numeric_matches, parameter_sweep, preference_sweep,
                          selection_metrics, validate_surfaces, winner_change)
from .inference import Sugeno, rule_id, rule_terms, sensitivity_models
from .ranking import CandidatePool, evidence, recommendation_rows, winning_explanations


DEFAULT_CONFIG = ROOT / "configs/fuzzy_model_v1.yaml"
DEFAULT_OUTPUT = ROOT / "results/fuzzy_scoring"
COVERAGE = ("full", "partial", "none", "no_candidates")
DISRUPTIONS = {"cancelled", "not_stopping"}


def describe_pool(pool):
    return {"requests": len(pool.requests), "candidate_memberships": len(pool.table),
            "eligible_memberships": int(pool.table.planned_slack_seconds.ge(0).sum()),
            "supported_memberships": len(pool.positions), "coverage": dict(
                (status, int((pool.coverage == status).sum())) for status in COVERAGE)}


def validation_experiment(config, numeric_config, model, artifact, itineraries):
    start, end = (config["validation"][key] for key in ("start", "end"))
    if pd.Timestamp(end) >= pd.Timestamp(numeric_config["test_start"]):
        raise ValueError("Validation must end before the frozen test period starts")
    if itineraries is None:
        itineraries = build_itineraries(start, end)
    if set(itineraries.service_date) != set(pd.date_range(start, end).strftime("%Y%m%d")):
        raise ValueError("The validation schedule does not cover the seven specified days")
    requests, candidates = request_pools(predict_itineraries(itineraries, artifact), numeric_config["request_grid"])
    pool = CandidatePool(candidates, requests, config["score_tolerance"])
    profiles, settings = config["preference_profiles"], config["sensitivity"]
    memberships = pool.memberships(model)
    metrics, winners, uncovered = {}, {}, 0
    for name, value in profiles.items():
        scores = model.scores(*memberships, value)
        weights, contributions = model.trace(*memberships, value)
        uncovered += int((weights.sum(axis=(1, 2, 3)) <= 0).sum())
        np.testing.assert_allclose(contributions.sum(axis=(1, 2, 3)), scores, atol=1e-12, rtol=0)
        winners[name] = pool.winners(scores)
        metrics[name] = selection_metrics(pool, winners[name])
    if uncovered or any(row["n_pareto_violations"] for row in metrics.values()):
        raise AssertionError("Validation failed rule coverage or Pareto checks")
    sweep, consistency, _ = preference_sweep(pool, model, settings)
    parameters = parameter_sweep(pool, model, profiles, settings, winners)
    report = {"start": start, "end": end, **describe_pool(pool), "profiles": metrics,
              "preference_consistency": consistency, "n_uncovered_scores": uncovered,
              "gtfs_versions": itineraries.groupby("service_date").gtfs_feed_version.first().astype(str).to_dict(),
              "parameter_settings": len(parameters) // len(profiles), "changed_frozen_parameters": False}
    return report, pd.concat([sweep, parameters], ignore_index=True).assign(scope="validation")


def replay_case(case, model, profiles, settings, tolerance):
    routes = pd.DataFrame(case["routes"])
    extra = routes.travel_time_minutes - routes.travel_time_minutes.min()
    time, risk = model.memberships(extra, routes.predicted_risk)
    selected = {}
    results = []

    def choose(values):
        options = routes.loc[values >= values.max() - tolerance]
        return options.sort_values(["travel_time_minutes", "predicted_risk", "route_id"]).route_id.iloc[0]

    for profile, value in profiles.items():
        scores = model.scores(time, risk, value)
        crisp = model.scores(time, risk, value, crisp=True)
        weights, contributions = model.trace(time, risk, value)

        by_route = {}
        for i, route in enumerate(routes.route_id):
            active = np.flatnonzero(weights[i].ravel() > 0)
            by_route[route] = {"score": float(scores[i]), "crisp_score": float(crisp[i]),
                               "active_rules": [dict(rule_id=rule_id(j), terms=rule_terms(j),
                                                     strength=float(weights[i].ravel()[j]),
                                                     consequent=float(model.rules.ravel()[j]),
                                                     contribution=float(contributions[i].ravel()[j])) for j in active]}
        selected[profile] = choose(scores)
        results.append({"profile": profile, "reliability_preference": value,
                        "preference_memberships": model.preference(value).tolist(), "routes": by_route,
                        "fuzzy_recommendation": selected[profile], "crisp_recommendation": choose(crisp),
                        "numeric_recommendation": next(r["recommendation"] for r in case["profiles"] if r["profile"] == profile)})
        if profile == "balanced":
            results[-1]["margin_b_minus_a"] = by_route["B"]["score"] - by_route["A"]["score"]
    for result in results:
        value = result["reliability_preference"]
        changed = []
        for change, alternative in sensitivity_models(model, settings):
            scores = alternative.scores(*alternative.memberships(extra, routes.predicted_risk), value)
            if choose(scores) != result["fuzzy_recommendation"]:
                changed.append(change)
        result["parameter_settings_that_change_winner"] = changed
    return {**case, "fuzzy_profiles": results, "memberships": {
        route: {"additional_time_minutes": int(extra.iloc[i]), "time": time[i].tolist(), "risk": risk[i].tolist()}
        for i, route in enumerate(routes.route_id)}}


def score_profiles(pool, model, profiles):
    time, risk = pool.memberships(model)
    score_rows, traces, recommendations, winners = [], [], [], {}
    agreement = {}
    for profile, value in profiles.items():
        scores = model.scores(time, risk, value)
        choices = pool.winners(scores)
        winners[profile] = choices
        routes, active = evidence(pool, model, profile, value, time, risk, scores, choices)
        explanation = winning_explanations(routes)
        fuzzy = recommendation_rows(pool, choices, "F1_" + profile, scores, explanation)
        crisp = model.scores(time, risk, value, crisp=True)
        crisp_choices = pool.winners(crisp)
        crisp_rows = recommendation_rows(pool, crisp_choices, "F0_" + profile, crisp)
        agreement[profile] = winner_change(choices, crisp_choices)
        recommendations.extend(row.assign(preference_profile=profile, reliability_preference=value)
                               for row in (fuzzy, crisp_rows))
        score_rows.append(routes)
        traces.append(active)
    return (pd.concat(score_rows, ignore_index=True), pd.concat(traces, ignore_index=True),
            pd.concat(recommendations, ignore_index=True), winners, agreement)


def verify_explanations(scores, traces, picks):
    keys = ["request_id", "route_id", "preference_profile"]
    ranked = scores.loc[scores.fuzzy_rank.notna(), keys + ["fuzzy_suitability", "dominant_rule", "is_recommended", "fuzzy_rank"]]
    totals = traces.groupby(keys, sort=False).agg(weight_sum=("strength", "sum"), total=("weighted_contribution", "sum"))
    audit = ranked.merge(totals, on=keys, how="left", validate="one_to_one")
    weights_error = float((audit.weight_sum - 1).abs().max())
    score_error = float((audit.total - audit.fuzzy_suitability).abs().max())
    if audit.total.isna().any() or weights_error > 1e-12 or score_error > 1e-12:
        raise AssertionError("An exported score cannot be reconstructed from its exported trace")
    selected = picks.loc[picks.policy.str.startswith("F1_") & picks.suitability.notna()]
    dominant = traces.sort_values(["strength", "rule_id"], ascending=[False, True]).drop_duplicates(keys)
    checks = selected.merge(dominant[keys + ["rule_id", "strength", "consequent"]], on=keys, validate="one_to_one", how="left")
    if (not checks.explanation.notna().all() or not checks.dominant_rule.eq(checks.rule_id).all()
            or not checks.dominant_rule_strength.eq(checks.strength).all()
            or not checks.dominant_rule_consequent.eq(checks.consequent).all()
            or not ranked.loc[ranked.is_recommended, "fuzzy_rank"].eq(1).all()):
        raise AssertionError("An explanation or ranking disagrees with the actual inference")
    return {"valid_scores": len(audit), "uncovered_scores": 0, "max_weight_sum_error": weights_error,
            "max_score_reconstruction_error": score_error, "verified_recommendation_explanations": len(checks),
            "activations_by_rule": traces.rule_id.value_counts().sort_index().to_dict()}


def compare_all(picks, requests):
    comparison, common_timing = compare_policies(picks, requests)
    combined_labels = OBSERVABLE | DISRUPTIONS
    matrix = picks.pivot(index="request_id", columns="policy", values="observed_label")
    common = matrix.index[matrix.isin(combined_labels).all(axis=1)]
    metrics = []
    for policy, rows in picks.groupby("policy", sort=False):
        known = rows[rows.observed_label.isin(combined_labels)]
        matched = known[known.request_id.isin(common)]
        recommended = rows.route_id.notna()
        needed = int(rows.coverage_status.eq("none").sum())
        counts = rows.observed_label.value_counts()
        metrics.append({"policy": policy, "n_combined_observed": len(known), "n_combined_feasible": int(known.observed_label.eq("feasible").sum()),
                        "combined_feasible_proxy": ratio(int(known.observed_label.eq("feasible").sum()), len(known)),
                        "n_common_combined": len(matched), "n_common_combined_feasible": int(matched.observed_label.eq("feasible").sum()),
                        "common_combined_feasible_proxy": ratio(int(matched.observed_label.eq("feasible").sum()), len(matched)),
                        "n_not_stopping": int(counts.get("not_stopping", 0)),
                        "cancellation_exposure_rate": ratio(int(counts.get("cancelled", 0)), len(known)),
                        "predicted_risk_coverage": ratio(int((recommended & rows.prediction_supported.eq(True)).sum()), int(recommended.sum())),
                        "n_fallback_needed": needed, "fallback_coverage": ratio(int(rows.fallback_used.sum()), needed)})
    return comparison.merge(pd.DataFrame(metrics), on="policy", validate="one_to_one"), common_timing, len(common)


def run(output, config_path, validation_itineraries=None):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    numeric_config = yaml.safe_load(frozen_input(config, "numeric_config").read_text(encoding="utf-8"))
    risk_path, history_path = (frozen_input(numeric_config, key) for key in ("risk_artifact", "history"))
    artifact = json.loads(risk_path.read_text(encoding="utf-8"))
    if artifact["selected_variant"] != numeric_config["risk_variant"] or artifact["dataset_sha256"] != numeric_config["history_sha256"]:
        raise ValueError("Expected the frozen M2b artifact and matching historical dataset")
    model = Sugeno.from_config(config)
    profiles, settings = config["preference_profiles"], config["sensitivity"]
    surfaces = validate_surfaces(model, settings["preference_steps"])
    validation, validation_sweep = validation_experiment(config, numeric_config, model, artifact, validation_itineraries)

    upstream = ROOT / config["numeric_dir"]
    for filename, digest in config["numeric_sha256"].items():
        if sha256(upstream / filename) != digest:
            raise ValueError(f"Frozen Numeric input has changed: {filename}")
    candidates = pd.read_parquet(upstream / "candidate_routes.parquet")
    requests = pd.read_parquet(upstream / "requests.parquet")
    expected = config["expected_test"]
    if (len(candidates), len(requests)) != (expected["candidates"], expected["requests"]):
        raise ValueError("Frozen test pool size mismatch")
    pool = CandidatePool(candidates, requests, config["score_tolerance"])
    np.testing.assert_array_equal(pool.coverage, requests.coverage_status)
    source_routes = candidates.drop_duplicates("route_id")
    predictions = predict_itineraries(source_routes, artifact)
    np.testing.assert_array_equal(source_routes.predicted_risk, predictions.predicted_risk)
    np.testing.assert_array_equal(source_routes.prediction_supported, predictions.prediction_supported)
    np.testing.assert_array_equal(source_routes.risk_model_version, predictions.risk_model_version)
    print(f"Validation passed; scoring {len(candidates):,} frozen test candidate memberships", flush=True)
    scores, traces, fuzzy, winners, model_agreement = score_profiles(pool, model, profiles)
    checks = verify_explanations(scores, traces, fuzzy)
    sweep, consistency, sequences = preference_sweep(pool, model, settings)
    if sweep.n_pareto_violations.ne(0).any():
        raise AssertionError("A preference sweep selected a dominated itinerary")
    parameters = parameter_sweep(pool, model, profiles, settings, winners)
    boundary = boundary_diagnostics(pool, model, settings["boundary_epsilon"])
    case = replay_case(json.loads((upstream / "route_case_results.json").read_text(encoding="utf-8")),
                       model, profiles, settings, config["score_tolerance"])
    numeric_sweep = pd.read_csv(upstream / "sensitivity_analysis.csv").assign(experiment="numeric_lambda", model="N1")
    if not numeric_sweep.n_predicted_risk.eq(sweep.n_predicted_risk.iloc[0]).all() or sweep.n_predicted_risk.nunique() != 1:
        raise ValueError("Numeric and Fuzzy sweep risk denominators differ")
    matches = numeric_matches(sweep, numeric_sweep, profiles)

    # Historical outcomes enter after every profile and sensitivity choice is fixed.
    history = pd.read_parquet(history_path)
    fuzzy, linkage = attach_history(source_routes, fuzzy, history)
    linkage["frozen_itineraries"] = linkage.pop("regenerated_itineraries")
    numeric = pd.read_parquet(upstream / "recommendations.parquet")
    relinked, _ = attach_history(source_routes, numeric.drop(columns=["observed_label", "realized_slack_seconds"]), history)
    for column in ("observed_label", "realized_slack_seconds"):
        pd.testing.assert_series_equal(numeric[column], relinked[column])
    picks = pd.concat([numeric, fuzzy], ignore_index=True)
    comparison, common_timing, common_combined = compare_all(picks, requests)
    numeric_picks = numeric.pivot(index="request_id", columns="policy", values="route_id").reindex(requests.request_id)
    for name, winner in winners.items():
        chosen = pool.table.reindex(winner).route_id.reset_index(drop=True)
        previous = numeric_picks["N1_" + name].reset_index(drop=True)
        both = chosen.notna() & previous.notna()
        model_agreement[name]["fuzzy_vs_numeric_n_changed"] = int((both & chosen.ne(previous)).sum())
        model_agreement[name]["fuzzy_vs_numeric_n_comparable"] = int(both.sum())
    report = {
        "version": config["version"], "config_sha256": sha256(config_path), "frozen_numeric_sha256": config["numeric_sha256"],
        "risk_model": artifact["selected_variant"], "risk_model_version": artifact["version"],
        "risk_artifact_sha256": numeric_config["risk_artifact_sha256"], "history_sha256": numeric_config["history_sha256"],
        "validation": validation, "test": {"start": numeric_config["test_start"], "end": numeric_config["test_end"],
                                           **describe_pool(pool), "distinct_itineraries": len(source_routes)},
        "shared_observed_requests": common_timing, "shared_combined_requests": common_combined,
        "historical_linkage": linkage, "inference": {**surfaces, **checks, "rules": model.rules.size},
        "sweep": {**consistency, "N1_endpoint_response": preference_response(numeric),
                  "parameter_settings": len(parameters) // len(profiles), "matched_budget": matches,
                  "fuzzy_crisp_distinct_route_sequences": {key: int(len(np.unique(value, axis=0))) for key, value in sequences.items()}},
        "profile_agreement": model_agreement, "test_is_exploratory": True,
    }
    directory = output / "figures"
    directory.mkdir(parents=True)
    scores.to_parquet(output / "route_scores.parquet", index=False)
    picks.to_parquet(output / "recommendations.parquet", index=False)
    traces.to_parquet(output / "rule_activations.parquet", index=False)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    pd.concat([validation_sweep, pd.concat([sweep, parameters, boundary, numeric_sweep]).assign(scope="test")],
              ignore_index=True).to_csv(output / "sensitivity_analysis.csv", index=False)
    write_json(output / "route_case_results.json", case)
    write_json(output / "evaluation_summary.json", report)
    figures.render(directory, model, profiles, sweep, numeric_sweep, comparison)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New results directory")
    parser.add_argument("--dataset-v2", type=Path, help="Check Fuzzy input and post-ranking linkage on Dataset V2")
    args = parser.parse_args()
    if args.dataset_v2:
        from src.generalization.dataset_v2_check import print_check

        print_check(args.dataset_v2, "fuzzy")
        return
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fuzzy-run-", dir=args.output.parent) as directory:
        staging = Path(directory) / "results"
        result = run(staging, args.config)
        staging.rename(args.output)
    print(f"Evaluated {result['test']['requests']:,} requests and {result['test']['candidate_memberships']:,} candidate memberships")
    print(args.output)


if __name__ == "__main__":
    main()
