"""Replay the survey route pair with frozen V1 scoring and rule activations."""

import numpy as np
import pandas as pd

from src.scoring.fuzzy.inference import PREFERENCE_TERMS, RISK_TERMS, TIME_TERMS, rule_id, rule_terms
from src.scoring.fuzzy.ranking import CandidatePool


def survey_pool(question, routes, tolerance):
    requests = pd.DataFrame([{"request_id": question, "service_date": None, "request_time": None}])
    candidates = pd.DataFrame(routes).assign(request_id=question, prediction_supported=True)
    pool = CandidatePool(candidates, requests, tolerance)
    if set(pool.table.route_id) != {"A", "B"} or not pool.supported.all():
        raise ValueError("The survey analysis requires two eligible, risk-supported routes A and B")
    return pool


def score_pairs(model, pool, preferences):
    """Score both models and retain the existing recommendation and rank policies."""
    memberships = pool.memberships(model)
    route_ids = pool.table.route_id.to_numpy()
    positions = {route: i for i, route in enumerate(route_ids)}
    rows = []
    for u in preferences:
        row = {"preference_u": float(u)}
        rankings = []
        for name, crisp in (("fuzzy", False), ("crisp", True)):
            scores = model.scores(*memberships, u, crisp=crisp)
            ranks = pool.ranks(scores)
            rankings.append(tuple(ranks))
            for route, i in positions.items():
                row[f"{name}_score_{route.lower()}"] = float(scores[i])
                row[f"{name}_rank_{route.lower()}"] = int(ranks[i])
            row[f"{name}_margin"] = row[f"{name}_score_b"] - row[f"{name}_score_a"]
            row[f"{name}_choice"] = str(route_ids[pool.winners(scores)[0]])
        row["abs_margin_difference"] = abs(row["fuzzy_margin"] - row["crisp_margin"])
        row["ranking_agreement"] = rankings[0] == rankings[1]
        row["decision_agreement"] = row["fuzzy_choice"] == row["crisp_choice"]
        rows.append(row)
    return pd.DataFrame(rows)


def decompose(model, pool, comparisons):
    """Export raw and hard memberships, and audit rule-level scores against inference."""
    time, risk = pool.memberships(model)
    routes = pool.table[["route_id", "travel_time_minutes", "additional_time_minutes",
                         "predicted_risk", "planned_slack_seconds"]]
    route_rows, rule_rows = [], []
    for pair in comparisons.itertuples(index=False):
        u = pair.preference_u
        pref = model.preference(u)
        weights, contributions = model.trace(time, risk, u)
        weights = weights.reshape(len(routes), -1)
        contributions = contributions.reshape(len(routes), -1)
        for i, route in enumerate(routes.to_dict("records")):
            route_id = route["route_id"]
            key = route_id.lower()
            crisp_index = np.ravel_multi_index(
                (pref.argmax(), time[i].argmax(), risk[i].argmax()), model.rules.shape)
            fuzzy_score = getattr(pair, f"fuzzy_score_{key}")
            crisp_score = getattr(pair, f"crisp_score_{key}")
            np.testing.assert_allclose(weights[i].sum(), 1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(contributions[i].sum(), fuzzy_score, atol=1e-12, rtol=0)
            np.testing.assert_allclose(model.rules.flat[crisp_index], crisp_score, atol=1e-12, rtol=0)
            route_row = {
                **route, "preference_u": u, "fuzzy_score": fuzzy_score, "crisp_score": crisp_score,
                "fuzzy_minus_crisp": fuzzy_score - crisp_score,
                "fuzzy_rank": getattr(pair, f"fuzzy_rank_{key}"), "crisp_rank": getattr(pair, f"crisp_rank_{key}"),
                "crisp_rule_id": rule_id(crisp_index), "fuzzy_active_rule_count": int((weights[i] > 0).sum()),
            }
            for label, terms, values in (("time", TIME_TERMS, time[i]), ("risk", RISK_TERMS, risk[i]),
                                         ("preference", PREFERENCE_TERMS, pref)):
                for j, (term, value) in enumerate(zip(terms, values)):
                    suffix = term.lower().replace("-", "_")
                    route_row[f"fuzzy_{label}_{suffix}"] = float(value)
                    route_row[f"crisp_{label}_{suffix}"] = int(j == values.argmax())
            route_rows.append(route_row)

            for variant, active in (("F1", np.flatnonzero(weights[i] > 0)), ("F0", [crisp_index])):
                for index in active:
                    time_label, risk_label, preference_label = rule_terms(index)
                    strength = float(weights[i, index]) if variant == "F1" else 1.0
                    consequent = float(model.rules.flat[index])
                    rule_rows.append({
                        "preference_u": u, "route_id": route_id, "model": variant, "rule_id": rule_id(index),
                        "time_label": time_label, "risk_label": risk_label, "preference_label": preference_label,
                        "activation_strength": strength, "consequent_score": consequent,
                        "weighted_contribution": strength * consequent,
                    })
    return pd.DataFrame(route_rows), pd.DataFrame(rule_rows)
