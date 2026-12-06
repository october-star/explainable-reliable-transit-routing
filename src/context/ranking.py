"""Replay V1 and score passenger contexts from the same scheduled candidate pool."""

import numpy as np
import pandas as pd

from src.scoring.fuzzy.inference import Sugeno
from src.scoring.fuzzy.ranking import ROUTE_FIELDS, CandidatePool

from .context_fuzzy import contextual_suitability
from .context_numeric import contextual_cost
from .membership_functions import comfort_membership
from .personal_transfer import pareto_flags, personal_transfer


MAIN_MODELS = ("N1", "F1", "N2", "F2")
EXTENSIONS = ("N2", "F2", "F2-Crisp")
SCORE_COLUMNS = {
    "N1": "n1_cost_minutes", "F1": "f1_suitability",
    "N2": "n2_cost_minutes", "F2": "f2_suitability", "F2-Crisp": "f2_crisp_suitability",
}


class ContextRanker:
    def __init__(self, candidates, requests, numeric_config, fuzzy_config):
        self.pool = CandidatePool(candidates, requests, fuzzy_config["score_tolerance"])
        table = self.pool.table
        self.slack = table.planned_slack_seconds.to_numpy()
        self.added_time = table.additional_time_minutes.to_numpy()
        self.groups = self.pool.groups
        self.n_requests = len(requests)
        self.n_routes = len(table)

        self.numeric_positions = np.lexsort(
            (table.route_id.to_numpy(), table.travel_time_minutes.to_numpy(), self.groups))
        self.numeric_order = np.argsort(self.numeric_positions)
        self.fuzzy_order = np.arange(self.n_routes)
        self.numeric_tolerance = numeric_config["cost_tie_tolerance_minutes"]
        self.lambdas = numeric_config["preference_profiles"]
        self.reliability_preferences = fuzzy_config["preference_profiles"]
        if self.lambdas.keys() != self.reliability_preferences.keys():
            raise ValueError("Numeric and Fuzzy must use the same preference profile names")

        model = Sugeno.from_config(fuzzy_config)
        time, risk = self.pool.memberships(model)
        self.base_scores = {}
        self.base_picks = {}
        times = table.travel_time_minutes.to_numpy()
        risks = table.predicted_risk.to_numpy(dtype=float, na_value=np.nan)
        for preference, weight in self.lambdas.items():
            n1 = np.where(self.pool.supported, times + (weight * 100) * risks, np.nan)
            f1 = np.full(self.n_routes, np.nan)
            f1[self.pool.positions] = model.scores(time, risk, self.reliability_preferences[preference])
            self.base_scores[preference] = {"N1": n1, "F1": f1}
            self.base_picks[preference] = {
                "N1": self.winners(n1, self.pool.supported, numeric=True, fallback=self.pool.b0),
                "F1": self.pool.winners(f1[self.pool.positions]),
            }

    def winners(self, loss, allowed, *, numeric, fallback):
        """Minimize loss with the original V1 model's deterministic tie order."""
        positions = np.flatnonzero(allowed)
        groups = self.groups[positions]
        order = self.numeric_order if numeric else self.fuzzy_order
        tolerance = self.numeric_tolerance if numeric else self.pool.tolerance
        best_loss = np.full(self.n_requests, np.inf)
        np.minimum.at(best_loss, groups, loss[positions])
        ties = loss[positions] <= best_loss[groups] + tolerance
        best_order = np.full(self.n_requests, self.n_routes)
        np.minimum.at(best_order, groups[ties], order[positions[ties]])
        positions_by_order = self.numeric_positions if numeric else self.fuzzy_order
        selected = np.r_[positions_by_order, -1][best_order]
        return selected if fallback is None else np.where(selected >= 0, selected, fallback)

    def context(self, profile):
        return personal_transfer(self.slack, self.added_time, profile)

    def extend(self, attributes, profile, preference, eta, alpha, models=EXTENSIONS):
        eligible = attributes.context_eligible.to_numpy()
        supported = eligible & self.pool.supported
        # Reuse the original fastest-eligible fallback within the personal constraints.
        fallback = self.winners(np.zeros(self.n_routes), eligible, numeric=True, fallback=None)
        comfort = attributes.membership_comfortable.to_numpy()
        n1, f1 = (self.base_scores[preference][name] for name in ("N1", "F1"))
        scores, picks = {}, {}
        for model in models:
            if model == "N2":
                score = contextual_cost(n1, comfort, eta)
            else:
                degree = comfort if model == "F2" else comfort_membership(self.slack / 60, profile, crisp=True)
                score = contextual_suitability(f1, degree, alpha)
            scores[model] = np.where(supported, score, np.nan)
            numeric = model == "N2"
            loss = score if numeric else -score
            picks[model] = self.winners(loss, supported, numeric=numeric, fallback=fallback)
        return scores, picks

    def recommendation_rows(self, picks, scores, attributes, profile, model):
        routes = self.pool.table.reindex(picks)[ROUTE_FIELDS].reset_index(drop=True)
        context = attributes.reindex(picks).reset_index(drop=True)
        result = pd.concat([self.pool.requests, routes, context], axis=1)
        result["model"] = model
        result["model_score"] = np.r_[scores, np.nan][picks]
        result["fallback_used"] = (picks >= 0) & result.model_score.isna()
        counts = np.bincount(self.groups[attributes.context_eligible.to_numpy()], minlength=self.n_requests)
        result["context_eligible_count"] = counts
        empty_reason = np.where(counts == 0, "no_context_eligible_route", "no_scheduled_route")
        if model in ("N1", "F1"):
            empty_reason = "no_scheduled_route"
        result["selection_status"] = np.select(
            [result.model_score.notna(), result.fallback_used, result.route_id.isna()],
            ["scored", "fastest_eligible_fallback", empty_reason], default="unclassified")
        for key, value in profile.parameters().items():
            result[key] = float(value) if value is not None else np.nan
        return result

    def audit_scenario(self, profile):
        attributes = self.context(profile)
        attributes["pareto_dominated_3d"] = pareto_flags(self.pool, attributes)
        return attributes

    def score_rows(self, attributes, scores, picks):
        columns = ["request_id", *ROUTE_FIELDS]
        result = pd.concat([self.pool.table[columns], attributes], axis=1)
        for model, values in scores.items():
            result[SCORE_COLUMNS[model]] = values
            selected = np.zeros(self.n_routes, dtype=bool)
            choice = picks[model]
            selected[choice[choice >= 0]] = True
            result[f"selected_{model.lower().replace('-', '_')}"] = selected
        return result
