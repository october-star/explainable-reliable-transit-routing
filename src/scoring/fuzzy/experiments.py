"""Preference, parameter, crisp-boundary and cross-model diagnostics."""

from itertools import product

import numpy as np
import pandas as pd

from src.scoring.evaluate import ratio

from .inference import sensitivity_models


def selection_metrics(pool, winners):
    picked = winners >= 0
    selected = pool.table.iloc[winners[picked]]
    baseline = pool.table.iloc[pool.b0[picked]]
    chosen_time = selected.travel_time_minutes.to_numpy(dtype=float)
    base_time = baseline.travel_time_minutes.to_numpy(dtype=float)
    known = selected.prediction_supported.to_numpy(dtype=bool)
    base_known = baseline.prediction_supported.to_numpy(dtype=bool)
    comparable = known & base_known
    risks = selected.predicted_risk.to_numpy(dtype=float, na_value=np.nan)
    base_risks = baseline.predicted_risk.to_numpy(dtype=float, na_value=np.nan)
    known_pareto = pd.Series(pool.pareto[winners[picked]]).dropna()
    return {
        "n_recommended": len(selected), "n_predicted_risk": int(known.sum()),
        "n_risk_comparable_with_b0": int(comparable.sum()),
        "mean_travel_time_minutes": float(chosen_time.mean()) if len(selected) else None,
        "mean_extra_time_vs_b0_minutes": float((chosen_time - base_time).mean()) if len(selected) else None,
        "mean_predicted_risk": float(risks[known].mean()) if known.any() else None,
        "mean_predicted_risk_reduction_vs_b0_pp": float(100 * (base_risks - risks)[comparable].mean()) if comparable.any() else None,
        "n_fallback": int((picked & pool.fallback).sum()), "n_pareto_evaluable": len(known_pareto),
        "n_pareto_violations": int(known_pareto.sum()),
    }


def winner_change(first, second):
    comparable = (first >= 0) & (second >= 0)
    changed = int((comparable & (first != second)).sum())
    return {"n_comparable": int(comparable.sum()), "n_changed": changed,
            "fraction_changed": ratio(changed, int(comparable.sum()))}


def preference_sweep(pool, model, settings):
    memberships = pool.memberships(model)
    preferences = np.linspace(0, 1, settings["preference_steps"] + 1)
    rows, diagnostics = [], {}
    sequences = {}
    for name, crisp in (("F1", False), ("F0", True)):
        prior = None
        choices = []
        for value in preferences:
            winner = pool.winners(model.scores(*memberships, value, crisp=crisp))
            previous = winner_change(prior, winner) if prior is not None else None
            rows.append({
                "experiment": "preference", "model": name, "reliability_preference": value,
                "n_changed_from_previous": previous["n_changed"] if previous else None,
                "n_comparable_with_previous": previous["n_comparable"] if previous else None,
                **selection_metrics(pool, winner),
            })
            choices.append(winner)
            prior = winner
        sequence = np.array(choices)
        sequences[name] = sequence
        risk = pool.table.predicted_risk.where(pool.table.prediction_supported).to_numpy(dtype=float)
        swept_risk = np.r_[risk, np.nan][sequence]
        swept_time = np.r_[pool.table.travel_time_minutes.to_numpy(dtype=float), np.nan][sequence]
        change = (sequence[:-1] != sequence[1:]) & (sequence[:-1] >= 0) & (sequence[1:] >= 0)
        diagnostics[name] = {
            "endpoint_response": winner_change(sequence[0], sequence[-1]),
            "adjacent_switches_total": int(change.sum()),
            "largest_adjacent_switch_count": int(change.sum(axis=1).max()),
            "requests_with_risk_increase": int((np.diff(swept_risk, axis=0) > 1e-12).any(axis=0).sum()),
            "requests_with_time_decrease": int((np.diff(swept_time, axis=0) < -1e-9).any(axis=0).sum()),
        }
    return pd.DataFrame(rows), diagnostics, sequences


def parameter_sweep(pool, model, profiles, settings, baseline):
    rows = []
    for details, perturbed in sensitivity_models(model, settings):
        memberships = pool.memberships(perturbed)
        for profile, value in profiles.items():
            winner = pool.winners(perturbed.scores(*memberships, value))
            rows.append({
                "experiment": "parameter", "model": "F1", **details, "preference_profile": profile,
                "reliability_preference": value, **winner_change(baseline[profile], winner),
                **selection_metrics(pool, winner),
            })
    return pd.DataFrame(rows)


def boundary_diagnostics(pool, model, epsilon):
    rows = []
    all_knots = [model.additional_time_minutes, model.risk_percent, model.reliability_preference]
    axes = ["additional_time_minutes", "risk_percent", "reliability_preference"]
    for axis, (name, knots) in enumerate(zip(axes, all_knots)):
        for boundary in ((knots[0] + knots[1]) / 2, (knots[1] + knots[2]) / 2):
            contexts = list(product(*(all_knots[j] for j in range(3) if j != axis)))
            for variant, crisp in (("F1", False), ("F0", True)):
                jumps = []
                for other in contexts:
                    left, right = list(other), list(other)
                    left.insert(axis, boundary - epsilon)
                    right.insert(axis, boundary + epsilon)
                    before = model.scores(*model.memberships(left[0], left[1] / 100), left[2], crisp=crisp)
                    after = model.scores(*model.memberships(right[0], right[1] / 100), right[2], crisp=crisp)
                    jumps.append(abs(float(after - before)))
                item = {"experiment": "boundary", "model": variant, "parameter": name, "boundary": boundary,
                        "epsilon": epsilon, "n_contexts": len(contexts), "max_absolute_score_jump": max(jumps),
                        "mean_absolute_score_jump": float(np.mean(jumps))}
                if axis == 2:
                    memberships = pool.memberships(model)
                    first = pool.winners(model.scores(*memberships, boundary - epsilon, crisp=crisp))
                    second = pool.winners(model.scores(*memberships, boundary + epsilon, crisp=crisp))
                    item.update(winner_change(first, second))
                rows.append(item)
    return pd.DataFrame(rows)


def validate_surfaces(model, grid_steps):
    time = np.linspace(0, 30, 121)
    risk = np.linspace(0, 0.1, 201)
    time_grid, risk_grid = np.meshgrid(time, risk, indexing="ij")
    memberships = model.memberships(time_grid, risk_grid)
    maximum_increase = 0.0
    lo, hi = np.inf, -np.inf
    for value in np.linspace(0, 1, grid_steps + 1):
        surface = model.scores(*memberships, value)
        maximum_increase = max(maximum_increase, float(np.diff(surface, axis=0).max()),
                               float(np.diff(surface, axis=1).max()))
        lo, hi = min(lo, float(surface.min())), max(hi, float(surface.max()))
    if maximum_increase > 1e-9 or lo < -1e-9 or hi > 100 + 1e-9:
        raise AssertionError("The Sugeno surface violated time/risk monotonicity or score bounds")
    return {"grid_points": int(time_grid.size * (grid_steps + 1)), "min_score": lo, "max_score": hi,
            "max_time_or_risk_score_increase": maximum_increase}


def numeric_matches(fuzzy, numeric, profiles):
    """Find sampled Numeric reference points at no greater mean time or risk."""
    result = []
    for name, u in profiles.items():
        point = fuzzy[(fuzzy.model == "F1") & (fuzzy.reliability_preference == u)].iloc[0]
        faster = numeric.loc[numeric.mean_extra_time_vs_b0_minutes <= point.mean_extra_time_vs_b0_minutes + 1e-9]
        safer = numeric.loc[numeric.mean_predicted_risk <= point.mean_predicted_risk + 1e-12]
        by_time = faster.sort_values(["mean_predicted_risk", "mean_extra_time_vs_b0_minutes"]).head(1)
        by_risk = safer.sort_values(["mean_extra_time_vs_b0_minutes", "mean_predicted_risk"]).head(1)
        dominated = ((faster.mean_predicted_risk <= point.mean_predicted_risk + 1e-12)
                     & ((faster.mean_predicted_risk < point.mean_predicted_risk - 1e-12)
                        | (faster.mean_extra_time_vs_b0_minutes < point.mean_extra_time_vs_b0_minutes - 1e-9))).any()

        def reference(rows):
            if rows.empty:
                return None
            row = rows.iloc[0]
            return {key: float(row[key]) for key in ["preference_lambda", "mean_extra_time_vs_b0_minutes", "mean_predicted_risk"]}

        result.append({"profile": name, "fuzzy_extra_minutes": float(point.mean_extra_time_vs_b0_minutes),
                       "fuzzy_predicted_risk": float(point.mean_predicted_risk),
                       "numeric_reference_at_most_time": reference(by_time), "numeric_reference_at_most_risk": reference(by_risk),
                       "dominated_by_sampled_numeric": bool(dominated)})
    return result
