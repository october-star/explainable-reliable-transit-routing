"""Predeclare context sweeps, then evaluate their fixed choices and matched trade-offs."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.scoring.evaluate import ratio
from src.scoring.fuzzy.ranking import ROUTE_FIELDS

from .evaluation import attach_outcomes, metrics, responsiveness
from .passenger_profiles import PassengerProfile
from .ranking import EXTENSIONS


@dataclass(frozen=True)
class SweepChoice:
    sweep: str
    scenario: str
    parameter: str
    value: float | None
    model: str
    profile: PassengerProfile
    eta: float
    alpha: float
    picks: np.ndarray


def choose_sweeps(ranker, scenarios, config):
    settings = config["sensitivity"]
    reference_id = settings["context_reference"]
    reference = scenarios[reference_id]
    preference = settings["preference"]
    eta, alpha = config["eta"], config["alpha"]

    def choose(sweep, scenario, parameter, value, profile, weight_n=eta, weight_f=alpha, models=EXTENSIONS):
        scores, picks = ranker.extend(ranker.context(profile), profile, preference, weight_n, weight_f, models)
        choices.extend(SweepChoice(sweep, scenario, parameter, value, model, profile, weight_n, weight_f, indices)
                       for model, indices in picks.items())
        return scores

    choices = []
    for h in settings["minimum_buffer"]:
        profile = replace(reference, h=h, c=settings["minimum_buffer_comfort_target"], D=None)
        choose("minimum_buffer", reference_id, "h", h, profile)
    for c in settings["comfort_target"]:
        choose("comfort_target", reference_id, "c", c, replace(reference, c=c, D=None))
    for budget in settings["time_budget"]:
        choose("time_budget", reference_id, "D", budget, replace(reference, D=budget))

    for scenario in settings["weight_scenarios"]:
        profile = scenarios[scenario]
        for weight in sorted(set(settings["eta"]) | {eta}):
            choose("eta", scenario, "eta", weight, profile, weight_n=weight, models=("N2",))
        for weight in sorted(set(settings["alpha"]) | {alpha}):
            choose("alpha", scenario, "alpha", weight, profile, weight_f=weight, models=("F2",))
        choose("crisp_ablation", scenario, "alpha", alpha, profile, models=("F2", "F2-Crisp"))

    boundary_scores = []
    for x in (-1, 1):
        c = reference.c + x * settings["boundary_epsilon_minutes"]
        boundary_scores.append(choose("comfort_boundary", reference_id, "c", c, replace(reference, c=c),
                                      models=("F2", "F2-Crisp")))
    boundary = {}
    for model, below in boundary_scores[0].items():
        delta = np.abs(below - boundary_scores[1][model])
        delta = delta[np.isfinite(delta)]
        boundary[model] = {"n_evaluable": len(delta), "max_absolute_score_change": float(delta.max()) if len(delta) else None}
    return choices, boundary


def evaluate_sweeps(ranker, choices, history, preference):
    records, previous = [], {}
    outcomes = {}
    crisp_references = {(choice.sweep, choice.scenario, choice.value): choice.picks
                        for choice in choices if choice.model == "F2"}
    for index, choice in enumerate(choices):
        routes = ranker.pool.table.reindex(choice.picks)[ROUTE_FIELDS].reset_index(drop=True)
        full_context = ranker.context(choice.profile)
        attributes = full_context.reindex(choice.picks).reset_index(drop=True)
        rows = attach_outcomes(pd.concat([routes, attributes], axis=1), history, choice.picks, choice.profile)
        group = (choice.sweep, choice.scenario, choice.model)
        prior = previous.get(group)
        prior_change = {} if prior is None else responsiveness(prior.picks, choice.picks)
        record = {
            "sweep": choice.sweep, "scenario": choice.scenario, "parameter": choice.parameter,
            "value": choice.value, "model": choice.model, "preference": preference, **choice.profile.parameters(),
            "eta_minutes": choice.eta, "alpha": choice.alpha,
            **metrics(rows), **{f"vs_previous_{key}": value for key, value in prior_change.items()},
        }
        if choice.model == "F2-Crisp":
            counterpart = crisp_references[choice.sweep, choice.scenario, choice.value]
            change = responsiveness(counterpart, choice.picks)
            record.update({f"vs_continuous_{key}": value for key, value in change.items()})
        records.append(record)
        previous[group] = choice
        if choice.sweep in ("eta", "alpha"):
            outcomes[index] = rows.personal_feasibility_proxy
    return pd.DataFrame(records), outcomes


def matched_tradeoffs(sensitivity, outcomes, choices, config):
    """Anchor at each model's default and match to the other model's realized trade-offs."""
    matches = []
    match_axes = ("mean_extra_time_vs_b0_minutes", "mean_comfort")
    for scenario in config["sensitivity"]["weight_scenarios"]:
        rows = sensitivity[sensitivity.scenario.eq(scenario)]
        sweeps = {model: rows[rows.sweep.eq(parameter)] for model, parameter in (("N2", "eta"), ("F2", "alpha"))}
        if any(sweep.mean_extra_time_vs_b0_minutes.isna().all() for sweep in sweeps.values()):
            continue
        for model, parameter, other_model in (("N2", "eta", "F2"), ("F2", "alpha", "N2")):
            reference = sweeps[model].loc[sweeps[model].value.eq(config[parameter])].iloc[0]
            alternatives = sweeps[other_model].copy()
            for axis, secondary in (match_axes, match_axes[::-1]):
                alternatives["gap"] = (alternatives[axis] - reference[axis]).abs()
                alternatives["secondary_gap"] = (alternatives[secondary] - reference[secondary]).abs()
                nearest = alternatives.sort_values(["gap", "secondary_gap", "value"]).iloc[0]
                ref_picks, other_picks = choices[reference.name].picks, choices[nearest.name].picks
                if not np.array_equal(ref_picks >= 0, other_picks >= 0):
                    raise AssertionError("Matched settings must recommend on the same requests")
                common = outcomes[reference.name].notna() & outcomes[nearest.name].notna()
                n_timing = int(common.sum())
                matches.append({
                    "scenario": scenario, "reference_model": model, "matched_on": axis,
                    "absolute_gap": float(nearest.gap), "n_recommended": int(reference.n_recommended),
                    "n_common_timing": n_timing, "n_route_switches": responsiveness(ref_picks, other_picks)["n_route_switches"],
                    model: summarize_match(reference, outcomes[reference.name][common], n_timing),
                    other_model: summarize_match(nearest, outcomes[nearest.name][common], n_timing),
                })
    return matches


def summarize_match(row, common_proxy, n_timing):
    weight = "eta_minutes" if row.model == "N2" else "alpha"
    return {
        weight: float(row[weight]),
        **{key: None if pd.isna(row[key]) else float(row[key]) for key in
           ("mean_extra_time_vs_b0_minutes", "mean_comfort", "mean_predicted_risk")},
        "common_personal_feasibility_proxy_rate": ratio(int(common_proxy.sum()), n_timing),
    }
