"""Rank Fuzzy and Crisp candidates under the shared route coverage policy."""

import numpy as np
import pandas as pd

from src.scoring.numeric_model import rank_costs
from src.scoring.pareto import dominated_routes

from .inference import RISK_TERMS, TIME_TERMS, rule_id, rule_terms


ROUTE_FIELDS = ["route_id", "transfer_id", "station", "travel_time_minutes", "planned_slack_seconds",
                "predicted_risk", "prediction_supported", "additional_time_minutes"]


class CandidatePool:
    """Keep one row identity and one common tie order for all fuzzy experiments."""

    def __init__(self, candidates, requests, tolerance):
        self.requests = requests[["request_id", "service_date", "request_time"]].reset_index(drop=True)
        self.table = candidates.sort_values(
            ["request_id", "travel_time_minutes", "predicted_risk", "route_id"]).reset_index(drop=True)
        if not self.requests.request_id.is_unique or self.table.duplicated(["request_id", "route_id"]).any():
            raise ValueError("Requests and request-route keys must be unique")
        self.groups = pd.Categorical(self.table.request_id, categories=self.requests.request_id).codes.astype(int)
        if (self.groups < 0).any():
            raise ValueError("A route has an unknown request")

        self.tolerance = tolerance
        times = self.table.travel_time_minutes.to_numpy(dtype=float)
        risks = self.table.predicted_risk.to_numpy(dtype=float, na_value=np.nan)
        slack = self.table.planned_slack_seconds.to_numpy(dtype=float)
        if not np.isfinite(times).all() or not np.isfinite(slack).all() or (times < 0).any():
            raise ValueError("Invalid scheduled time or slack")
        eligible = slack >= 0
        self.supported = eligible & self.table.prediction_supported.to_numpy(dtype=bool)
        if not np.isfinite(risks[self.supported]).all() or ((risks[self.supported] < 0) | (risks[self.supported] > 1)).any():
            raise ValueError("A supported route requires a probability in [0, 1]")

        fastest = np.full(len(self.requests), np.inf)
        np.minimum.at(fastest, self.groups[eligible], times[eligible])
        self.table["additional_time_minutes"] = np.where(eligible, times - fastest[self.groups], np.nan)
        possible = np.flatnonzero(eligible)
        order = np.lexsort((self.table.route_id.to_numpy()[possible], times[possible], self.groups[possible]))
        b0 = possible[order]
        self.b0 = np.full(len(self.requests), -1)
        _, first = np.unique(self.groups[b0], return_index=True)
        self.b0[self.groups[b0[first]]] = b0[first]

        self.positions = np.flatnonzero(self.supported)
        self.support_groups = self.groups[self.positions]
        eligible_counts = np.bincount(self.groups[eligible], minlength=len(self.requests))
        supported_counts = np.bincount(self.support_groups, minlength=len(self.requests))
        self.coverage = np.select([eligible_counts == 0, supported_counts == 0, supported_counts == eligible_counts],
                                  ["no_candidates", "none", "full"], default="partial")
        self.fallback = self.coverage == "none"
        self.pareto = pd.array([None] * len(self.table), dtype="boolean")
        self.blocks = [group.index.to_numpy() for _, group in self.table.loc[self.supported].groupby("request_id", sort=False)]
        for block in self.blocks:
            flags = dominated_routes(self.table.loc[block, ["route_id", "travel_time_minutes", "predicted_risk"]].to_dict("records"))
            self.pareto[block] = list(flags.values())

    def memberships(self, model):
        supported = self.table.iloc[self.positions]
        return model.memberships(supported.additional_time_minutes, supported.predicted_risk)

    def winners(self, scores):
        highest = np.full(len(self.requests), -np.inf)
        np.maximum.at(highest, self.support_groups, scores)
        tied = scores >= highest[self.support_groups] - self.tolerance
        winners = np.full(len(self.requests), len(self.table), dtype=int)
        np.minimum.at(winners, self.support_groups[tied], self.positions[tied])
        return np.where(winners == len(self.table), self.b0, winners)

    def ranks(self, scores):
        all_scores = np.full(len(self.table), np.nan)
        all_scores[self.positions] = scores
        ranks = pd.array([None] * len(self.table), dtype="Int64")
        for block in self.blocks:
            for position, rank in rank_costs(-all_scores[block], self.tolerance).items():
                ranks[block[position]] = rank
        return ranks


def evidence(pool, model, profile, value, time, risk, scores, winners):
    weights, contributions = model.trace(time, risk, value)
    weights, contributions = weights.reshape(-1, 27), contributions.reshape(-1, 27)
    if not np.allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0) or not np.allclose(
            contributions.sum(axis=1), scores, atol=1e-12, rtol=0):
        raise AssertionError("Rule trace must reproduce the Sugeno score")
    dominant = weights.argmax(axis=1)
    selected = np.zeros(len(pool.table), dtype=bool)
    selected[winners[winners >= 0]] = True
    scored = pool.table.iloc[pool.positions][["request_id", *ROUTE_FIELDS]].copy()
    scored["preference_profile"] = profile
    scored["reliability_preference"] = value
    scored["fuzzy_suitability"] = scores
    scored["dominant_rule"] = [rule_id(i) for i in dominant]
    scored["dominant_rule_strength"] = weights[np.arange(len(weights)), dominant]
    scored["dominant_rule_consequent"] = model.rules.ravel()[dominant]
    scored["fuzzy_rank"] = pool.ranks(scores)[pool.positions]
    scored["is_recommended"] = selected[pool.positions]
    scored["pareto_dominated"] = pool.pareto[pool.positions]
    scored["coverage_status"] = pool.coverage[pool.support_groups]
    for i, term in enumerate(TIME_TERMS):
        scored[f"time_membership_{term.lower()}"] = time[:, i]
    for i, term in enumerate(RISK_TERMS):
        scored[f"risk_membership_{term.lower()}"] = risk[:, i]
    # Preserve unscored candidates with empty suitability, ranks and rule traces.
    unscored = pool.table.loc[~pool.supported, ["request_id", *ROUTE_FIELDS]].copy()
    unscored["preference_profile"] = profile
    unscored["reliability_preference"] = value
    unscored["is_recommended"] = selected[~pool.supported]
    unscored["coverage_status"] = pool.coverage[pool.groups[~pool.supported]]
    rows, rules = np.nonzero(weights > 0)
    active = scored.iloc[rows][["request_id", "route_id", "preference_profile"]].reset_index(drop=True)
    active["rule_id"] = [rule_id(i) for i in rules]
    active["strength"] = weights[rows, rules]
    active["consequent"] = model.rules.ravel()[rules]
    active["weighted_contribution"] = contributions[rows, rules]
    routes = pd.concat([scored, unscored], ignore_index=True) if not unscored.empty else scored.reset_index(drop=True)
    return routes, active


def recommendation_rows(pool, winners, policy, score_values, explanation=None):
    routes = pool.table.reindex(winners)[ROUTE_FIELDS].reset_index(drop=True).copy()
    result = pd.concat([pool.requests.copy(), routes], axis=1)
    result["policy"] = policy
    all_scores = np.full(len(pool.table), np.nan)
    all_scores[pool.positions] = score_values
    result["suitability"] = np.r_[all_scores, np.nan][winners]
    result["fallback_used"] = pool.fallback
    result["coverage_status"] = pool.coverage
    result["pareto_dominated"] = pd.array(np.r_[pool.pareto.to_numpy(), None][winners], dtype="boolean")
    result["explanation"] = None
    result.loc[pool.fallback, "explanation"] = "Fastest eligible route selected because this request has no available timing-risk estimate."
    if explanation is not None:
        result = result.merge(explanation, on=["request_id", "route_id"], how="left", validate="one_to_one")
        result["explanation"] = result["rule_explanation"].combine_first(result["explanation"])
        result = result.drop(columns="rule_explanation")
    return result


def describe_rule(index, strength, consequent):
    time, risk, preference = rule_terms(index)
    return (f"IF added time is {time} AND timing risk is {risk} AND preference is {preference}, "
            f"THEN the rule score is {consequent:g}. Activation strength {strength:.6f}.")


def winning_explanations(scores):
    selected = scores.loc[scores.is_recommended & scores.dominant_rule.notna(),
                          ["request_id", "route_id", "dominant_rule", "dominant_rule_strength",
                           "dominant_rule_consequent", "additional_time_minutes", "predicted_risk", "fuzzy_suitability"]].copy()
    selected["rule_explanation"] = [
        f"Adds {row.additional_time_minutes:.2f} min, with predicted timing risk {100 * row.predicted_risk:.3f}%. "
        f"Weighted suitability {row.fuzzy_suitability:.3f}/100. Strongest rule {row.dominant_rule}. "
        + describe_rule(int(row.dominant_rule[1:]) - 1, row.dominant_rule_strength, row.dominant_rule_consequent)
        for row in selected.itertuples(index=False)
    ]
    return selected[["request_id", "route_id", "rule_explanation", "dominant_rule",
                     "dominant_rule_strength", "dominant_rule_consequent"]]
