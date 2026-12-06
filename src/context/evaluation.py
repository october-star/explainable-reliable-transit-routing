"""Evaluate frozen selections using scheduled attributes and historical outcomes."""

import numpy as np
import pandas as pd

from src.scoring.evaluate import OBSERVABLE, mean, ratio

DISRUPTIONS = {"cancelled", "not_stopping"}


def attach_outcomes(rows, history_by_candidate, picks, profile):
    """Missing recommendations and unknown/disrupted timing have nullable proxy labels."""
    outcomes = history_by_candidate.reindex(picks).reset_index(drop=True)
    observed = outcomes.observed_label.fillna("no_route")
    actual = outcomes.realized_slack_seconds
    timing_known = observed.isin(OBSERVABLE)
    if actual[timing_known].isna().any():
        raise ValueError("A binary timing label requires a realized slack value")
    return rows.assign(
        observed_label=observed,
        realized_slack_seconds=actual,
        realized_personal_slack_minutes=(actual / 60 - profile.h).where(timing_known),
        personal_feasibility_proxy=(actual >= 60 * profile.h).where(timing_known, pd.NA).astype("boolean"),
    )


def metrics(rows, common_timing=None):
    recommended = rows.route_id.notna()
    picked = rows[recommended]
    n, n_rec = len(rows), len(picked)
    satisfied = int(picked.meets_minimum.sum())
    n_violations = int((~picked.within_time_budget.astype(bool)).sum())
    comfort = picked.membership_comfortable
    timing_known = rows.personal_feasibility_proxy.notna()
    timing_and_disruptions = timing_known | rows.observed_label.isin(DISRUPTIONS)
    dominated = picked.get("pareto_dominated_3d", pd.Series(dtype="boolean")).dropna()
    cancelled = int(rows.observed_label.eq("cancelled").sum())
    feasible = int(rows.personal_feasibility_proxy.sum())
    result = {
        "n_requests": n, "n_recommended": n_rec, "n_no_recommendation": n - n_rec,
        "recommendation_coverage": ratio(n_rec, n), "no_recommendation_rate": ratio(n - n_rec, n),
        "n_meets_minimum": satisfied, "personal_requirement_satisfaction": ratio(satisfied, n),
        "minimum_satisfaction_given_recommendation": ratio(satisfied, n_rec),
        "n_budget_violations": n_violations, "time_budget_violation_rate": ratio(n_violations, n_rec),
        "mean_comfort": mean(comfort), "low_comfort_rate": ratio(int(comfort.lt(.5).sum()), n_rec),
        "full_comfort_rate": ratio(int(comfort.eq(1).sum()), n_rec),
        "mean_extra_time_vs_b0_minutes": mean(picked.additional_time_minutes),
        "n_predicted_risk": int(picked.predicted_risk.notna().sum()),
        "mean_predicted_risk": mean(picked.predicted_risk),
        "n_timing_observed": int(timing_known.sum()),
        "historical_transfer_feasibility": ratio(int(rows.observed_label.eq("feasible").sum()), int(timing_known.sum())),
        "n_personal_proxy_feasible": feasible,
        "personal_feasibility_proxy_rate": ratio(feasible, int(timing_known.sum())),
        "n_disruption_or_timing_observed": int(timing_and_disruptions.sum()),
        "combined_personal_feasibility_proxy_rate": ratio(feasible, int(timing_and_disruptions.sum())),
        "n_cancelled": cancelled, "cancellation_exposure_rate": ratio(cancelled, int(timing_and_disruptions.sum())),
        "n_not_stopping": int(rows.observed_label.eq("not_stopping").sum()),
        "n_unknown": int(rows.observed_label.eq("unknown").sum()),
        "n_unique_selected_transfers": int(picked.transfer_id.nunique()),
        "n_unique_personal_shortfall_transfers": int(rows.loc[rows.personal_feasibility_proxy.eq(False), "transfer_id"].nunique()),
        "n_pareto_evaluable_3d": len(dominated), "n_pareto_violations_3d": int(dominated.sum()),
    }
    if common_timing is not None:
        result["n_common_timing"] = int(common_timing.sum())
        result["common_personal_feasibility_proxy_rate"] = ratio(
            int(rows.loc[common_timing, "personal_feasibility_proxy"].sum()), result["n_common_timing"])
    return result


def responsiveness(before, after):
    """Separate changes between two routes from changes in recommendation availability."""
    both = (before >= 0) & (after >= 0)
    switched = int((both & (before != after)).sum())
    lost = int(((before >= 0) & (after < 0)).sum())
    gained = int(((before < 0) & (after >= 0)).sum())
    return {
        "n_both_recommended": int(both.sum()),
        "n_route_switches": switched,
        "n_lost_recommendation": lost,
        "n_gained_recommendation": gained,
        "route_switch_rate_when_both_recommended": ratio(switched, int(both.sum())),
        "any_change_rate": ratio(switched + lost + gained, len(before)),
    }


def compare_main(batches, picks, scenarios, preferences, models):
    table, response = [], []
    for preference in preferences:
        for scenario in scenarios:
            rows_by_model = {model: batches[scenario, preference, model] for model in models}
            common_timing = pd.DataFrame({m: rows.personal_feasibility_proxy.notna()
                                          for m, rows in rows_by_model.items()}).all(axis=1)
            for model, rows in rows_by_model.items():
                comparison = responsiveness(picks["P0", preference, model], picks[scenario, preference, model])
                table.append({
                    "scenario": scenario, "preference": preference, "model": model, **scenarios[scenario].parameters(),
                    **metrics(rows, common_timing), **{f"vs_p0_{name}": value for name, value in comparison.items()},
                })

        for model in models:
            for before in scenarios:
                for after in scenarios:
                    change = responsiveness(picks[before, preference, model], picks[after, preference, model])
                    response.append({"preference": preference, "model": model,
                                     "from_scenario": before, "to_scenario": after, **change})
    return pd.DataFrame(table), response
