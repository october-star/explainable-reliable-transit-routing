"""Run Experiment B against the frozen Numeric/Fuzzy replay and transfer history."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.risk.prepare_dataset import ROOT, sha256
from src.scoring.evaluate import attach_history
from src.scoring.run_experiment import frozen_input, write_json

from .context_fuzzy import contextual_suitability
from .evaluation import attach_outcomes, compare_main
from .membership_functions import comfort_membership
from .passenger_profiles import load_profiles
from .ranking import MAIN_MODELS, SCORE_COLUMNS, ContextRanker
from .sensitivity import choose_sweeps, evaluate_sweeps, matched_tradeoffs

DEFAULT_CONFIG = ROOT / "configs/passenger_context_v1.yaml"
DEFAULT_OUTPUT = ROOT / "results/passenger_context"
FROZEN_NUMERIC_FILES = ("candidate_routes.parquet", "requests.parquet", "recommendations.parquet", "route_case_results.json")


def settings(config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    numeric = yaml.safe_load(frozen_input(config, "numeric_config").read_text(encoding="utf-8"))
    fuzzy = yaml.safe_load(frozen_input(config, "fuzzy_config").read_text(encoding="utf-8"))
    profiles = load_profiles(config)
    p0 = profiles["P0"]
    if (p0.h, p0.c, p0.D) != (0, 0, None):
        raise ValueError("P0 must be the context-neutral control")
    return config, numeric, fuzzy, profiles


def case_replay(source, config, numeric, fuzzy, profiles):
    requests = pd.DataFrame([{"request_id": "AB", "service_date": None, "request_time": None}])
    routes = pd.DataFrame(source["routes"]).assign(request_id="AB", transfer_id=None)
    ranker = ContextRanker(routes, requests, numeric, fuzzy)
    eta, alpha = config["eta"], config["alpha"]
    p2 = profiles["P2"]
    cases = dict(profiles)
    cases.update({
        "minimum_above_a": replace(p2, h=6.001),
        "budget_below_b": replace(p2, D=3.999),
        "no_eligible_route": replace(p2, h=6.001, D=3.999),
        "inclusive_boundaries": replace(p2, h=6, D=4),
        "zero_weights": p2,
    })
    records = []
    for key, profile in cases.items():
        attributes = ranker.audit_scenario(profile)
        for pref in ranker.base_scores:
            weight_n = 0 if key == "zero_weights" else eta
            weight_f = 0 if key in ("P0", "zero_weights") else alpha
            scores, picks = ranker.extend(attributes, profile, pref, weight_n, weight_f)
            scores.update(ranker.base_scores[pref])
            picks.update(ranker.base_picks[pref])
            rows = ranker.score_rows(attributes, scores, picks).drop(columns=["request_id", "transfer_id"])
            selected = {model: ranker.pool.table.route_id.get(indices[0]) for model, indices in picks.items()}
            records.append({
                "scenario": key, "preference": pref, **profile.parameters(), "eta_minutes": weight_n,
                "alpha": weight_f, "recommendations": selected,
                "routes": rows.astype(object).where(rows.notna(), None).to_dict("records"),
            })

    def record(key):
        return next(row for row in records if row["scenario"] == key and row["preference"] == "balanced")

    heavy = record("P2")
    neutral = record("P0")
    tight = record("budget_below_b")
    no_route = record("no_eligible_route")
    inclusive = record("inclusive_boundaries")
    zero = record("zero_weights")
    checks = {
        "p0_matches_v1": all(row["recommendations"]["N2"] == row["recommendations"]["N1"]
                             and row["recommendations"]["F2"] == row["recommendations"]["F1"]
                             for row in records if row["scenario"] == "P0"),
        "heavy_luggage_comfort": bool(np.isclose(heavy["routes"][0]["membership_comfortable"], 3 / 7)
                                       and heavy["routes"][1]["membership_comfortable"] == 1),
        "soft_comfort_discounts_low_slack": heavy["routes"][0]["f2_suitability"] < neutral["routes"][0]["f1_suitability"],
        "above_a_minimum_excludes_a": not record("minimum_above_a")["routes"][0]["context_eligible"],
        "below_b_budget_excludes_b": all(tight["recommendations"][model] == "A" for model in ("N2", "F2"))
                                      and not tight["routes"][1]["context_eligible"],
        "empty_context_reports_no_route": all(no_route["recommendations"][model] is None
                                              for model in ("N2", "F2", "F2-Crisp")),
        "h_and_d_are_inclusive": all(row["context_eligible"] for row in inclusive["routes"]),
        "zero_weights_restore_v1_scores": all(np.isclose(row["n1_cost_minutes"], row["n2_cost_minutes"])
                                               and np.isclose(row["f1_suitability"], row["f2_suitability"])
                                               for row in zero["routes"]),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"A/B boundary checks failed: {failed}")

    # Hold the frozen case's V1 scores fixed while varying A's scheduled slack.
    profile = p2
    epsilon = config["sensitivity"]["boundary_epsilon_minutes"]
    slacks = np.unique(np.r_[np.linspace(profile.h, profile.c + 2, 181),
                             profile.c - epsilon, profile.c, profile.c + epsilon])
    a, b = ranker.base_scores["time_first"]["F1"]
    b_score = float(contextual_suitability(b, comfort_membership(ranker.slack[1] / 60, profile), alpha))
    boundary = []
    for model in ("F2", "F2-Crisp"):
        degree = comfort_membership(slacks, profile, crisp=model == "F2-Crisp")
        a_score = contextual_suitability(a, degree, alpha)
        boundary.extend({"model": model, "a_slack_minutes": float(s), "a_score": float(q),
                         "b_score": b_score, "recommendation": "A" if q >= b_score - ranker.pool.tolerance else "B"}
                        for s, q in zip(slacks, a_score))
    return {"source": source["source"], "source_section": source["source_section"], "checks": checks,
            "replays": records, "controlled_comfort_boundary": boundary}


def frozen_test(fuzzy):
    upstream = ROOT / fuzzy["numeric_dir"]
    for filename in FROZEN_NUMERIC_FILES:
        if sha256(upstream / filename) != fuzzy["numeric_sha256"][filename]:
            raise ValueError(f"Frozen Numeric input has changed: {filename}")
    return upstream


def verify_baselines(ranker, numeric_path, fuzzy_path):
    audited = 0
    for model, path, column in (("N1", numeric_path, "numeric_cost"), ("F1", fuzzy_path, "suitability")):
        columns = ["request_id", "route_id", "policy", "fallback_used", column]
        frozen = pd.read_parquet(path, columns=columns)
        for preference, base in ranker.base_picks.items():
            original = frozen[frozen.policy.eq(f"{model}_{preference}")].set_index("request_id")
            original = original.loc[ranker.pool.requests.request_id].reset_index(drop=True)
            picks = base[model]
            actual = ranker.pool.table.route_id.reindex(picks).reset_index(drop=True)
            pd.testing.assert_series_equal(actual, original.route_id)
            scores = np.r_[ranker.base_scores[preference][model], np.nan][picks]
            np.testing.assert_allclose(scores, original[column], atol=1e-12, rtol=0)
            np.testing.assert_array_equal((picks >= 0) & np.isnan(scores), original.fallback_used)
            audited += len(actual)
    return audited


def choose_main(ranker, profiles, config):
    rows, route_scores, picks = {}, [], {}
    for scenario, profile in profiles.items():
        attributes = ranker.audit_scenario(profile)
        eta = config["eta"]
        alpha = 0 if scenario == "P0" else config["alpha"]
        for pref in ranker.base_picks:
            scores, decisions = ranker.extend(attributes, profile, pref, eta, alpha)
            scores.update(ranker.base_scores[pref])
            decisions.update(ranker.base_picks[pref])
            detail = ranker.score_rows(attributes, scores, decisions).assign(
                scenario=scenario, preference=pref, eta_minutes=eta, alpha=alpha,
                lambda_minutes_per_risk_pp=ranker.lambdas[pref],
                reliability_preference=ranker.reliability_preferences[pref], **profile.parameters())
            route_scores.append(detail)
            for model in MAIN_MODELS:
                key = scenario, pref, model
                choice = decisions[model]
                picks[key] = choice
                result = ranker.recommendation_rows(choice, scores[model], attributes, profile, model)
                result["eta_minutes"] = eta if model == "N2" else np.nan
                result["alpha"] = alpha if model == "F2" else np.nan
                base_model = {"N2": "N1", "F2": "F1"}.get(model, model)
                result["v1_score"] = np.r_[scores[base_model], np.nan][choice]
                if model in ("N2", "F2"):
                    recommended = choice >= 0
                    if not result.loc[recommended, "context_eligible"].all():
                        raise AssertionError(f"{model} selected a route violating a hard constraint")
                    if scenario == "P0":
                        np.testing.assert_array_equal(choice, decisions[{"N2": "N1", "F2": "F1"}[model]])
                    result["explanation"] = [explain_context(row) for row in result.itertuples(index=False)]
                rows[key] = result.assign(scenario=scenario, preference=pref, score_type=SCORE_COLUMNS[model])
            np.testing.assert_array_equal(decisions["N2"] >= 0, decisions["F2"] >= 0)
    return rows, route_scores, picks


def explain_context(row):
    if pd.isna(row.route_id):
        return "No candidate meets both the minimum personal buffer and the time budget."
    description = (
        f"The route leaves {row.personal_slack_minutes:.2f} min after the personal minimum "
        f"and adds {row.additional_time_minutes:.2f} min over the fastest scheduled route. "
        f"Transfer-time comfort is {row.comfort_term.lower()} "
        f"(tight {row.membership_tight:.3f}, comfortable {row.membership_comfortable:.3f})."
    )
    if row.fallback_used:
        return description + " The fastest eligible route was selected because timing risk was unavailable."
    risk = f" M2b estimates {100 * row.predicted_risk:.3f}% operational timing risk."
    if row.model == "N2":
        penalty = row.eta_minutes * (1 - row.membership_comfortable)
        return description + risk + f" The comfort shortfall adds {penalty:.2f} equivalent min to the Numeric V1 cost."
    return description + risk + (
        f" Combining Fuzzy V1 suitability {row.v1_score:.2f}/100 with comfort "
        f"at weight {row.alpha:.2f} gives {row.model_score:.2f}/100."
    )


def run(output, config_path, *, case_only=False):
    config, numeric, fuzzy, profiles = settings(config_path)
    upstream = frozen_test(fuzzy)
    source = json.loads((upstream / "route_case_results.json").read_text(encoding="utf-8"))
    case = case_replay(source, config, numeric, fuzzy, profiles)
    output.mkdir(parents=True)
    write_json(output / "route_case_results.json", case)
    if case_only:
        return {"case_checks": case["checks"]}
    print("A/B replay passed. Ranking frozen candidates and sensitivity settings.", flush=True)

    requests = pd.read_parquet(upstream / "requests.parquet")
    candidates = pd.read_parquet(upstream / "candidate_routes.parquet")
    expected = fuzzy["expected_test"]
    if (len(requests), len(candidates), candidates.transfer_id.nunique()) != (
            expected["requests"], expected["candidates"], config["expected_distinct_transfers"]):
        raise ValueError("Frozen replay population has changed")
    if set(candidates.risk_model) != {numeric["risk_variant"]} or candidates.risk_model_version.nunique() != 1:
        raise ValueError("One frozen M2b risk version is required")
    ranker = ContextRanker(candidates, requests, numeric, fuzzy)
    np.testing.assert_array_equal(ranker.pool.coverage, requests.coverage_status)
    ready, route_scores, picks = choose_main(ranker, profiles, config)
    sweep_choices, boundary = choose_sweeps(ranker, profiles, config)

    # All main, ablation and sensitivity choices are fixed before any outcomes are read.
    verified = verify_baselines(ranker, upstream / "recommendations.parquet", frozen_input(config, "fuzzy_baselines"))
    history = pd.read_parquet(frozen_input(numeric, "history"))
    history_by_candidate, linkage = attach_history(
        candidates.drop_duplicates("route_id"), ranker.pool.table[["transfer_id"]], history)
    linkage["frozen_itineraries"] = linkage.pop("regenerated_itineraries")
    evaluated = {key: attach_outcomes(rows, history_by_candidate, picks[key], profiles[key[0]])
                 for key, rows in ready.items()}
    comparison, response = compare_main(evaluated, picks, profiles, ranker.base_picks, MAIN_MODELS)
    preference = config["sensitivity"]["preference"]
    sensitivity, outcomes = evaluate_sweeps(ranker, sweep_choices, history_by_candidate, preference)
    matches = matched_tradeoffs(sensitivity, outcomes, sweep_choices, config)

    summary = {
        "version": config["version"], "config_sha256": sha256(config_path),
        "input_sha256": {
            "numeric_config": config["numeric_config_sha256"], "fuzzy_config": config["fuzzy_config_sha256"],
            "numeric_inputs": {filename: fuzzy["numeric_sha256"][filename] for filename in FROZEN_NUMERIC_FILES},
            "fuzzy_recommendations": config["fuzzy_baselines_sha256"],
            "history": numeric["history_sha256"],
        },
        "risk_model": numeric["risk_variant"], "risk_model_version": candidates.risk_model_version.iloc[0],
        "test": {"start": numeric["test_start"], "end": numeric["test_end"], "requests": len(requests),
                 "candidates": len(candidates), "distinct_transfers": candidates.transfer_id.nunique(),
                 "history_service_days": history.service_date.nunique()},
        "main_combinations": len(comparison), "main_request_evaluations": sum(map(len, evaluated.values())),
        "candidate_score_rows": sum(map(len, route_scores)), "sensitivity_rows": len(sensitivity),
        "baseline_request_selections_verified": verified,
        "case_checks": case["checks"], "historical_linkage": linkage,
        "matched_tradeoffs": matches, "responsiveness": response, "comfort_boundary_score_change": boundary,
    }
    pd.concat(evaluated.values(), ignore_index=True).to_parquet(output / "recommendations.parquet", index=False)
    pd.concat(route_scores, ignore_index=True).to_parquet(output / "route_scores.parquet", index=False)
    comparison.to_csv(output / "scenario_comparison.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_analysis.csv", index=False)
    write_json(output / "evaluation_summary.json", summary)
    from .figures import render
    render(output / "figures", comparison, sensitivity, summary, case)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New results directory")
    parser.add_argument("--case-only", action="store_true", help="Evaluate only the Bern/Olten route case")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".passenger-context-", dir=args.output.parent) as directory:
        staging = Path(directory) / "results"
        summary = run(staging, args.config, case_only=args.case_only)
        staging.rename(args.output)
    if args.case_only:
        print(f"Passed {len(summary['case_checks'])} A/B checks.")
    else:
        print(f"Evaluated {summary['main_request_evaluations']:,} request positions across {summary['main_combinations']} groups.")
    print(args.output)


if __name__ == "__main__":
    main()
