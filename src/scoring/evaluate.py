"""Evaluate fixed request decisions with history joined after ranking."""

import numpy as np
import pandas as pd

from .numeric_model import score_request, sensitivity_choices


SCORING_COLUMNS = ["route_id", "travel_time_minutes", "planned_slack_seconds", "station",
                   "transfer_id", "predicted_risk", "prediction_supported"]
OBSERVABLE = {"feasible", "insufficient_time"}


def choose_all(requests, candidates, profiles, lambdas, tolerance):
    groups = iter(candidates[["request_id", *SCORING_COLUMNS]].groupby("request_id", sort=False))
    group_id, group = next(groups, (None, None))
    scores, recommendations, coverage = [], [], []
    totals = {name: np.zeros(len(lambdas)) for name in
              ("time", "time_extra", "risk", "risk_reduction", "picked", "risk_n", "risk_pair_n", "changed")}
    nonmonotone_time = nonmonotone_risk = 0
    for req in requests.itertuples(index=False):
        if group_id == req.request_id:
            routes = group[SCORING_COLUMNS].to_dict("records")
            group_id, group = next(groups, (None, None))
        else:
            routes = []
        picks, scored, dominated, status = score_request(routes, profiles, tolerance)
        day_fields = {"request_id": req.request_id, "service_date": req.service_date, "request_time": req.request_time}
        eligible = [r for r in routes if r["planned_slack_seconds"] >= 0]
        coverage.append(dict(
            **day_fields, coverage_status=status, candidate_count=len(routes), eligible_count=len(eligible),
            supported_count=len(dominated), nondominated_count=sum(not flag for flag in dominated.values()),
        ))
        scores.extend(dict(request_id=req.request_id, **row) for row in scored)
        route_fields = dict.fromkeys(SCORING_COLUMNS)
        for pick in picks:
            route = pick["route"]
            fields = route or route_fields
            recommendations.append(dict(
                **day_fields, **fields, policy=pick["policy"], numeric_cost=pick["numeric_cost"],
                fallback_used=pick["fallback_used"], coverage_status=status,
                pareto_dominated=dominated.get(fields["route_id"]),
            ))

        base = picks[0]["route"]
        if base is None:
            continue
        sweep = sensitivity_choices(routes, lambdas, tolerance)
        time = np.array([r["travel_time_minutes"] for r in sweep], dtype=float)
        risk = np.array([r["predicted_risk"] for r in sweep], dtype=float)
        known = np.isfinite(risk)
        totals["picked"] += 1
        totals["time"] += time
        totals["time_extra"] += time - base["travel_time_minutes"]
        totals["changed"] += [r["route_id"] != base["route_id"] for r in sweep]
        totals["risk"] += np.where(known, risk, 0)
        totals["risk_n"] += known
        if base["prediction_supported"]:
            totals["risk_pair_n"] += known
            totals["risk_reduction"] += np.where(known, 100 * (base["predicted_risk"] - risk), 0)
        nonmonotone_time += bool((np.diff(time) < -tolerance).any())
        nonmonotone_risk += bool((np.diff(risk[known]) > 1e-12).any())
    if group_id is not None:
        raise ValueError("A candidate group has no matching request")
    sweep_rows = pd.DataFrame({
        "preference_lambda": lambdas, "n_recommended": totals["picked"].astype(int),
        "n_predicted_risk": totals["risk_n"].astype(int), "n_risk_comparable_with_b0": totals["risk_pair_n"].astype(int),
        "mean_travel_time_minutes": ratio(totals["time"], totals["picked"]),
        "mean_extra_time_vs_b0_minutes": ratio(totals["time_extra"], totals["picked"]),
        "mean_predicted_risk": ratio(totals["risk"], totals["risk_n"]),
        "mean_predicted_risk_reduction_vs_b0_pp": ratio(totals["risk_reduction"], totals["risk_pair_n"]),
        "n_changed_from_b0": totals["changed"].astype(int),
    })
    checks = {"n_requests_time_decreased_with_lambda": nonmonotone_time,
              "n_requests_predicted_risk_increased_with_lambda": nonmonotone_risk}
    return pd.DataFrame(scores), pd.DataFrame(recommendations), pd.DataFrame(coverage), sweep_rows, checks


def ratio(numerator, denominator):
    if np.isscalar(denominator):
        return numerator / denominator if denominator else None
    return np.divide(numerator, denominator, out=np.full(len(denominator), np.nan), where=denominator != 0)


def attach_history(itineraries, recommendations, history):
    keys = ["service_date", "gtfs_feed_version", "station", "planned_slack_seconds", "min_transfer_seconds",
            "planned_arrival", "planned_departure", "incoming_trip_id", "outgoing_trip_id",
            "incoming_stop_sequence", "outgoing_stop_sequence"]
    in_period = history[history.service_date.isin(itineraries.service_date)]
    overlap = itineraries.merge(in_period[["transfer_id", *keys]], on="transfer_id", how="left",
                                validate="many_to_one", indicator=True, suffixes=("", "_history"))
    linked = overlap["_merge"].eq("both")
    for key in keys:
        if not overlap.loc[linked, key].eq(overlap.loc[linked, f"{key}_history"]).all():
            raise ValueError(f"Historical and regenerated itineraries disagree on {key}")
    expected = set(in_period.transfer_id)
    found = set(overlap.loc[linked, "transfer_id"])
    if found != expected or not linked.all():
        raise ValueError("Regenerated transfer identities differ from the frozen historical test window")
    result = recommendations.merge(in_period[["transfer_id", "label", "realized_slack_seconds"]],
                                   on="transfer_id", how="left", validate="many_to_one")
    result = result.rename(columns={"label": "observed_label"})
    result["observed_label"] = result.observed_label.fillna("no_route")
    return result, {"regenerated_itineraries": len(itineraries), "linked_itineraries": int(linked.sum()),
                    "distinct_linked_transfers": len(found), "frozen_test_transfers": len(expected)}


def compare_policies(recommendations, coverage):
    picked = recommendations[recommendations.route_id.notna()].copy()
    policies = list(recommendations.policy.unique())
    matrix = recommendations.pivot(index="request_id", columns="policy", values="observed_label")
    common_ids = matrix.index[matrix.isin(OBSERVABLE).all(axis=1)]
    base = picked.loc[picked.policy.eq("B0"), ["request_id", "travel_time_minutes", "predicted_risk"]]
    base = base.rename(columns={"travel_time_minutes": "b0_time", "predicted_risk": "b0_risk"})
    available = picked.merge(base, on="request_id", validate="many_to_one")
    comparison = []
    for policy in policies:
        rows = available[available.policy.eq(policy)]
        observed = rows[rows.observed_label.isin(OBSERVABLE)]
        common = observed[observed.request_id.isin(common_ids)]
        both_risk = rows.predicted_risk.notna() & rows.b0_risk.notna()
        dominated_known = rows.pareto_dominated.dropna()
        counts = rows.observed_label.value_counts()
        comparison.append({
            "policy": policy, "n_requests": len(coverage), "n_recommended": len(rows),
            "mean_travel_time_minutes": mean(rows.travel_time_minutes),
            "mean_extra_time_vs_b0_minutes": mean(rows.travel_time_minutes - rows.b0_time),
            "mean_predicted_risk": mean(rows.predicted_risk), "n_with_predicted_risk": int(rows.predicted_risk.notna().sum()),
            "mean_predicted_risk_reduction_vs_b0_pp": mean(
                100 * (rows.loc[both_risk, "b0_risk"] - rows.loc[both_risk, "predicted_risk"])),
            "n_paired_risk_comparisons": int(both_risk.sum()),
            "n_observed": len(observed), "n_feasible": int(counts.get("feasible", 0)),
            "n_insufficient_time": int(counts.get("insufficient_time", 0)),
            "n_cancelled": int(counts.get("cancelled", 0)), "n_unknown": int(counts.get("unknown", 0)),
            "observed_feasible_rate": ratio(int(counts.get("feasible", 0)), len(observed)),
            "n_common_observed": len(common), "n_common_feasible": int(common.observed_label.eq("feasible").sum()),
            "common_observed_feasible_rate": ratio(int(common.observed_label.eq("feasible").sum()), len(common)),
            "n_pareto_evaluable": len(dominated_known), "n_pareto_violations": int(dominated_known.sum()),
            "pareto_violation_rate": ratio(int(dominated_known.sum()), len(dominated_known)),
            "n_fallback": int(rows.fallback_used.sum()),
            "n_unique_selected_transfers": rows.transfer_id.nunique(),
            "n_distinct_shortfall_transfers": rows.loc[rows.observed_label.eq("insufficient_time"), "transfer_id"].nunique(),
        })
    return pd.DataFrame(comparison), len(common_ids)


def mean(series):
    values = series.dropna()
    return float(values.mean()) if len(values) else None


def preference_response(recommendations):
    picks = recommendations.pivot(index="request_id", columns="policy", values="route_id")
    compare = picks[["N1_time_first", "N1_reliability_first"]].dropna()
    changed = int(compare.N1_time_first.ne(compare.N1_reliability_first).sum())
    return {"n_comparable": len(compare), "n_changed": changed, "fraction_changed": ratio(changed, len(compare))}
