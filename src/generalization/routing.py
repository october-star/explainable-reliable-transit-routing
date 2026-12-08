"""Replay V1 routing strategies and audit outcomes at request, event and day levels."""

import numpy as np
import pandas as pd

from src.routing.candidate_routes import request_pools
from src.scoring.evaluate import OBSERVABLE, SCORING_COLUMNS, attach_history, choose_all, ratio
from src.scoring.fuzzy.experiments import boundary_diagnostics, numeric_matches, preference_sweep
from src.scoring.fuzzy.inference import Sugeno, sensitivity_models
from src.scoring.fuzzy.ranking import CandidatePool
from src.scoring.fuzzy.run_experiment import DISRUPTIONS, compare_all, score_profiles, verify_explanations
from src.scoring.numeric_model import sensitivity_choices

from .risk import LABELS, day_means

ANCHORS = {
    ("additional_time_minutes[1]", 7.0): "time_first",
    ("risk_percent[2]", 4.0): "balanced",
}


def aggregate_sweep(sweep):
    sweep = sweep.copy()
    n_supported = sweep.n_predicted_risk.to_numpy(dtype=int)
    # Unsupported recommendations take B0, so they add zero minutes to the numerator.
    sweep["mean_extra_time_vs_b0_minutes"] = ratio(
        (sweep.mean_extra_time_vs_b0_minutes * sweep.n_recommended).to_numpy(dtype=float), n_supported
    )
    return sweep


def matched_budget_decisions(pool, fuzzy, fuzzy_sweep, numeric_sweep, profiles, tolerance):
    if numeric_sweep.n_predicted_risk.nunique() != 1 or fuzzy_sweep.n_predicted_risk.nunique() != 1:
        raise ValueError("Budget comparisons require common risk coverage across preferences")
    if numeric_sweep.n_predicted_risk.iloc[0] != fuzzy_sweep.n_predicted_risk.iloc[0]:
        raise ValueError("Numeric and Fuzzy budgets have different risk coverage")
    if not numeric_sweep.n_predicted_risk.iloc[0]:
        return pd.DataFrame(), pd.DataFrame()

    matches = pd.json_normalize(numeric_matches(aggregate_sweep(fuzzy_sweep), aggregate_sweep(numeric_sweep), profiles),
                                sep="_")
    lambda_col = "numeric_reference_at_most_time_preference_lambda"
    budget_rows = matches.dropna(subset=[lambda_col])
    weights = budget_rows[lambda_col].unique().tolist()
    picks = {}
    for request, candidates in pool.table.groupby("request_id", sort=False):
        routes = candidates[SCORING_COLUMNS].to_dict("records")
        chosen = sensitivity_choices(routes, weights, tolerance)
        picks[request] = {weight: route for weight, route in zip(weights, chosen)}
    records = []
    for _, match in budget_rows.iterrows():
        name, weight = match["profile"], match[lambda_col]
        for item in fuzzy[fuzzy.policy.eq(f"F1_{name}")].itertuples(index=False):
            numeric = picks.get(item.request_id, {}).get(weight)
            if numeric is None or pd.isna(item.predicted_risk) or not numeric["prediction_supported"]:
                continue
            records.append({"request_id": item.request_id, "service_date": item.service_date, "profile": name,
                            "numeric_lambda": weight, "fuzzy_route_id": item.route_id, "numeric_route_id": numeric["route_id"],
                            "fuzzy_transfer_id": item.transfer_id, "numeric_transfer_id": numeric["transfer_id"],
                            "fuzzy_minutes": item.travel_time_minutes, "numeric_minutes": numeric["travel_time_minutes"],
                            "fuzzy_risk": item.predicted_risk, "numeric_risk": numeric["predicted_risk"]})
    return matches, pd.DataFrame(records)


def evaluate_budget_pairs(matches, pairs, history, bootstrap):
    if pairs.empty:
        return matches, pairs
    pairs = pairs.copy()
    events = history.set_index("transfer_id").label
    for name in ("fuzzy", "numeric"):
        pairs[f"{name}_label"] = pairs[f"{name}_transfer_id"].map(events)
    pairs["time_delta_minutes"] = pairs.fuzzy_minutes - pairs.numeric_minutes
    pairs["risk_delta_pp"] = 100 * (pairs.fuzzy_risk - pairs.numeric_risk)
    outcome_labels = OBSERVABLE | DISRUPTIONS
    rows = []
    for profile, group in pairs.groupby("profile", sort=False):
        both_timing = group.fuzzy_label.isin(OBSERVABLE) & group.numeric_label.isin(OBSERVABLE)
        both_known = group.fuzzy_label.isin(outcome_labels) & group.numeric_label.isin(outcome_labels)
        n_timing = int(both_timing.sum())
        n_known = int(both_known.sum())
        paired_fuzzy = group.loc[both_timing, "fuzzy_label"].eq("feasible").astype(int)
        paired_numeric = group.loc[both_timing, "numeric_label"].eq("feasible").astype(int)
        delta = paired_fuzzy - paired_numeric
        low, high = day_means(group.loc[both_timing, "service_date"], 100 * delta, bootstrap)
        risk_low, risk_high = day_means(group.service_date, group.risk_delta_pp, bootstrap)
        time_low, time_high = day_means(group.service_date, group.time_delta_minutes, bootstrap)
        rows.append({
            "profile": profile, "n_paired_predicted": len(group),
            "n_different_routes": int(group.fuzzy_route_id.ne(group.numeric_route_id).sum()),
            "time_delta_minutes": group.time_delta_minutes.mean(), "time_delta_ci_low": time_low,
            "time_delta_ci_high": time_high, "risk_delta_pp": group.risk_delta_pp.mean(),
            "risk_delta_ci_low": risk_low, "risk_delta_ci_high": risk_high,
            "n_paired_timing": n_timing, "timing_feasibility_delta_pp": ratio(int(delta.sum()) * 100, n_timing),
            "timing_feasibility_delta_ci_low": low, "timing_feasibility_delta_ci_high": high,
            "n_paired_known": n_known, "fuzzy_cancelled": int(group.loc[both_known, "fuzzy_label"].eq("cancelled").sum()),
            "numeric_cancelled": int(group.loc[both_known, "numeric_label"].eq("cancelled").sum()),
        })
    return matches.merge(pd.DataFrame(rows), on="profile", how="left", validate="one_to_one"), pairs


def anchor_changes(pool, model, config, winners, itineraries, overlap):
    summaries, detail = [], []
    timetable = itineraries.set_index("route_id")
    risk_settings = config["sensitivity"]
    profiles = config["preference_profiles"]
    for settings, candidate in sensitivity_models(model, risk_settings):
        key = settings["parameter"], settings["perturbed_value"]
        if key not in ANCHORS:
            continue
        profile = ANCHORS[key]
        previous = winners[profile]
        changed = candidate.scores(*pool.memberships(candidate), profiles[profile])
        winner = pool.winners(changed)
        comparable = (previous >= 0) & (winner >= 0) & ~pool.fallback
        changed = comparable & (previous != winner)
        swaps = pool.requests.loc[changed].reset_index(drop=True)
        swap_fields = ["route_id", "transfer_id", "station", "travel_time_minutes", "predicted_risk"]
        for name, selection in (("base", previous), ("new", winner)):
            chosen = pool.table.iloc[selection[changed]][swap_fields].reset_index(drop=True)
            route = timetable.reindex(chosen.route_id)
            chosen["event_overlap"] = chosen.transfer_id.map(overlap)
            chosen["timetable"] = (chosen.station.astype(str) + " " + route.planned_arrival.to_numpy()
                                   + "/" + route.planned_departure.to_numpy())
            swaps = pd.concat([swaps, chosen.add_prefix(f"{name}_")], axis=1)
        pair_columns = ["base_transfer_id", "new_transfer_id"]
        timetable_columns = ["base_timetable", "new_timetable"]
        frequency = swaps.value_counts(timetable_columns)
        n_supported = int(comparable.sum())
        n_selected = int(((previous >= 0) & (winner >= 0)).sum())
        summaries.append({**settings, "profile": profile, "n_comparable_requests": n_selected,
                          "n_risk_supported_requests": n_supported, "n_changed": len(swaps),
                          "request_switch_rate": ratio(len(swaps), n_selected),
                          "supported_switch_rate": ratio(len(swaps), n_supported),
                          "n_unique_transfer_pairs": len(swaps.drop_duplicates(pair_columns)),
                          "n_timetable_pairs": len(frequency),
                          "top_timetable_pair_share": ratio(int(frequency.head(1).sum()), len(swaps)),
                          "top_3_timetable_pairs_share": ratio(int(frequency.head(3).sum()), len(swaps))})
        detail.append(swaps.assign(parameter=settings["parameter"], profile=profile))
    return pd.DataFrame(summaries), pd.concat(detail, ignore_index=True)


def event_level(picks, history):
    scope = history.set_index("transfer_id").event_overlap
    selected = picks[picks.route_id.notna()].assign(event_overlap=lambda rows: rows.transfer_id.map(scope))
    unique = selected.drop_duplicates(["policy", "transfer_id"])
    rows = []
    for policy in picks.policy.unique():
        events = unique[unique.policy.eq(policy)]
        counts = selected[selected.policy.eq(policy)].groupby("transfer_id").size()
        for level in ("all", "shared", "od_only"):
            subset = events if level == "all" else events[events.event_overlap.eq(level)]
            labels = subset.observed_label.value_counts()
            rows.append({
                "policy": policy, "event_overlap": level, "n_selected": len(subset),
                "n_timing_labelled": int(subset.observed_label.isin(OBSERVABLE).sum()),
                "n_any_known": int(subset.observed_label.isin(OBSERVABLE | DISRUPTIONS).sum()),
                "n_selected_request_exposures": int(counts.reindex(subset.transfer_id).sum()),
                **{f"n_{name}": int(labels.get(name, 0)) for name in LABELS},
            })
    return pd.DataFrame(rows)


def evaluate_routing(group, itineraries, history, service_dates, numeric, fuzzy, bootstrap):
    requests, candidates = request_pools(itineraries, numeric["request_grid"], service_dates=service_dates)
    for table in (requests, candidates):
        table["request_id"] = group + ":" + table.request_id
    grid = numeric["sensitivity"]
    lambdas = np.linspace(grid["start"], grid["stop"], round((grid["stop"] - grid["start"]) / grid["step"]) + 1)
    tolerance = numeric["cost_tie_tolerance_minutes"]
    _, numeric_picks, coverage, numeric_sweep, numeric_response = choose_all(
        requests, candidates, numeric["preference_profiles"], lambdas, tolerance
    )
    model = Sugeno.from_config(fuzzy)
    pool = CandidatePool(candidates, requests, fuzzy["score_tolerance"])
    np.testing.assert_array_equal(pool.coverage, coverage.coverage_status)
    scores, traces, fuzzy_picks, winners, agreement = score_profiles(pool, model, fuzzy["preference_profiles"])
    fidelity = verify_explanations(scores, traces, fuzzy_picks) if len(pool.positions) else {}
    sweep, response, _ = preference_sweep(pool, model, fuzzy["sensitivity"])
    response["N1"] = numeric_response
    boundary = boundary_diagnostics(pool, model, fuzzy["sensitivity"]["boundary_epsilon"])
    matches, pairs = matched_budget_decisions(pool, fuzzy_picks, sweep, numeric_sweep, fuzzy["preference_profiles"], tolerance)
    anchors, switches = anchor_changes(pool, model, fuzzy, winners, itineraries, history.set_index("transfer_id").event_overlap)

    picks, linkage = attach_history(itineraries, pd.concat([numeric_picks, fuzzy_picks], ignore_index=True), history)
    comparison, _, _ = compare_all(picks, coverage)
    matches, pairs = evaluate_budget_pairs(matches, pairs, history, bootstrap)
    daily = []
    for day, batch in picks.groupby("service_date", sort=True):
        stats, _, _ = compare_all(batch, coverage.loc[coverage.service_date.eq(day)])
        daily.append(stats.assign(service_date=day))
    frontier = pd.concat([aggregate_sweep(numeric_sweep).assign(model="N1"),
                          aggregate_sweep(sweep)], ignore_index=True)
    return {
        "routing_model_comparison": comparison, "routing_daily": pd.concat(daily, ignore_index=True),
        "event_level_evaluation": event_level(picks, history), "budget_comparison": matches, "budget_pairs": pairs,
        "time_risk_frontier": frontier, "anchor_sensitivity": anchors, "anchor_switches": switches,
        "boundary_smoothness": boundary, "recommendations": picks, "requests": coverage,
        "diagnostics": {"preference_response": response, "fuzzy_crisp_agreement": agreement,
                        "explanation_fidelity": fidelity, "history_linkage": linkage},
        "case_candidates": pool.table,
    }
