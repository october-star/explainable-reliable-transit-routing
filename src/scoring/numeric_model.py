"""Deterministic B0, B1 and N1 rankings with common missing-risk rules."""

from math import isfinite

import numpy as np

from .pareto import dominated_routes


def numeric_route_cost(travel_time_minutes, predicted_risk, preference_lambda):
    if predicted_risk is None or not isfinite(predicted_risk) or not 0 <= predicted_risk <= 1:
        raise ValueError("Risk must be a finite probability")
    if (not isfinite(travel_time_minutes) or travel_time_minutes < 0
            or not isfinite(preference_lambda) or preference_lambda < 0):
        raise ValueError("Travel time and preference must be finite and non-negative")
    return travel_time_minutes + preference_lambda * 100 * predicted_risk


def fastest_route(routes):
    return min(routes, key=lambda r: (r["travel_time_minutes"], r["route_id"]), default=None)


def max_slack_route(routes):
    return min(routes, key=lambda r: (-r["planned_slack_seconds"], r["travel_time_minutes"], r["route_id"]), default=None)


def eligible_and_supported(routes):
    eligible = []
    for route in routes:
        slack = route["planned_slack_seconds"]
        time = route["travel_time_minutes"]
        if not isfinite(slack) or not isfinite(time) or time < 0:
            raise ValueError("Scheduled slack and travel time must be finite and travel time non-negative")
        if slack >= 0:
            eligible.append(route)
    eligible.sort(key=lambda r: (r["travel_time_minutes"], r["route_id"]))
    supported = [r for r in eligible if r["prediction_supported"]]
    for route in supported:
        numeric_route_cost(route["travel_time_minutes"], route["predicted_risk"], 0)
    return eligible, supported


def cost_matrix(routes, lambdas):
    times = np.array([route["travel_time_minutes"] for route in routes])
    risks_pp = 100 * np.array([route["predicted_risk"] for route in routes])
    weights = np.asarray(lambdas, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Preference must be finite and non-negative")
    return times + weights[:, None] * risks_pp


def rank_costs(costs, tolerance):
    # The input order breaks cost ties by time, then stable route identifier.
    order = np.argsort(costs, kind="stable").tolist()
    ranked = []
    first = 0
    while first < len(order):
        end = first + 1
        while end < len(order) and costs[order[end]] <= costs[order[first]] + tolerance:
            end += 1
        ranked.extend(sorted(order[first:end]))
        first = end
    return {idx: rank for rank, idx in enumerate(ranked, 1)}


def score_request(routes, profiles, tolerance):
    """Return pre-trip ranks and picks. The supplied historic outcome is never consulted."""
    if len({r["route_id"] for r in routes}) != len(routes):
        raise ValueError("Route identifiers must be unique within a request")
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Cost tie tolerance must be finite and non-negative")
    eligible, supported = eligible_and_supported(routes)
    coverage = ("no_candidates" if not eligible else "none" if not supported
                else "full" if len(supported) == len(eligible) else "partial")
    dominated = dominated_routes(supported)
    fastest = fastest_route(eligible)
    picks = [
        {"policy": "B0", "route": fastest, "numeric_cost": None, "fallback_used": False},
        {"policy": "B1", "route": max_slack_route(eligible), "numeric_cost": None, "fallback_used": False},
    ]
    scores = []
    matrix = cost_matrix(supported, list(profiles.values()))
    for (profile, preference), costs in zip(profiles.items(), matrix):
        ranks = rank_costs(costs, tolerance)
        scored = {route["route_id"]: (float(costs[i]), ranks[i]) for i, route in enumerate(supported)}
        best = next((i for i, rank in ranks.items() if rank == 1), None)
        picks.append({
            "policy": f"N1_{profile}", "route": supported[best] if best is not None else fastest,
            "numeric_cost": float(costs[best]) if best is not None else None,
            "fallback_used": best is None and fastest is not None,
        })
        for route in routes:
            rid = route["route_id"]
            cost, rank = scored.get(rid, (None, None))
            scores.append({
                "route_id": rid, "preference_profile": profile, "preference_lambda": preference,
                "numeric_cost": cost, "numeric_rank": rank, "coverage_status": coverage,
                "pareto_dominated": dominated.get(rid),
            })
    return picks, scores, dominated, coverage


def sensitivity_choices(routes, lambdas, tolerance):
    eligible, supported = eligible_and_supported(routes)
    matrix = cost_matrix(supported, lambdas)
    if not supported:
        return [fastest_route(eligible)] * len(lambdas)
    tied = matrix <= matrix.min(axis=1, keepdims=True) + tolerance
    return [supported[i] for i in tied.argmax(axis=1)]
