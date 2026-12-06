"""Generate controlled explanation stimuli from frozen routes and project rankers."""

from dataclasses import replace

import numpy as np
import pandas as pd

from src.context.ranking import ContextRanker
from src.scoring.fuzzy.inference import PREFERENCE_TERMS, RISK_TERMS, TIME_TERMS, Sugeno, rule_id, rule_terms

CONDITIONS = ("E0", "E1", "E2")
RISK_NOTE = (
    "Estimated risk is the model's chance of having too little transfer time under the standard station "
    "requirement, assuming trains run. It excludes cancellations and does not estimate risk for your "
    "personal buffer. Planned spare time is the scheduled time left after the standard station requirement."
)
PREFERENCES = {
    "balanced": "You give travel time and reliability balanced importance.",
    "reliability_first": "You place a high priority on a reliable transfer.",
}
# For C02–C06, these are original request and route IDs in the frozen candidate table.
# The two selected rows form the choice set. A/B labels are local to each case.
CASE_INPUTS = (
    ("C02", "Close risk estimates", "reliability_first", None, "20261116-W3600-024780",
     "aba1c59fcfd99d1f4c75", "8c60f6357da2b061b890"),
    ("C03", "A few extra minutes for a lower estimate", "reliability_first", None, "20261116-W3600-021600",
     "5acb0d854894baa0d62f", "6cf0ef55084b697263b1"),
    ("C04", "Heavy luggage", "balanced", "P2", "20261117-W3600-022620",
     "09fff069c037d7d5a758", "a702b7c4048ed7bb04ef"),
    ("C05", "Minimum and comfort target", "balanced", "P3", "20261117-W3600-021600",
     "a7b17e20e944626ee694", "3f2b95197d57da27aecd"),
    ("C06", "Time budget conflict", "balanced", "P4", "20261118-W3600-022620",
     "3f2b95197d57da27aecd", "85e167d8e578df4d91ef"),
)


def risk_text(probability):
    return f"{100 * probability:.3f}%" if probability is not None else "Unavailable"


def linguistic_term(memberships):
    active = [(term.lower(), degree) for term, degree in memberships.items() if degree > 0]
    if len(active) == 1:
        return active[0][0]
    if abs(active[0][1] - active[1][1]) < 0.2:
        return f"between {active[0][0]} and {active[1][0]}"
    first, second = sorted(active, key=lambda entry: entry[1], reverse=True)
    return f"mostly {first[0]} with some {second[0]}"


def transfer_need(context):
    if context is None:
        return ""
    minimum, target, budget = (context[key] for key in ("h_minutes", "c_minutes", "D_minutes"))
    brief = {
        "Heavy Luggage": " You are carrying a large suitcase.",
        "Increased Transfer Needs": " You need extra time to move between platforms.",
        "Heavy Luggage + Time-sensitive": " You are carrying luggage and have a tight schedule.",
    }.get(context["name"], "")
    text = brief + f" You need at least {minimum:g} minutes of planned spare time and would prefer {target:g} minutes."
    if budget is not None:
        text += f" You can spend at most {budget:g} extra minutes compared with the faster listed route."
    return text


def trace(model, additional_time, probability, value):
    time, risk = model.memberships(additional_time, probability)
    preference = model.preference(value)
    strengths, contributions = model.trace(time, risk, value)
    return {
        "time_memberships": dict(zip(TIME_TERMS, time.tolist())),
        "risk_memberships": dict(zip(RISK_TERMS, risk.tolist())),
        "preference_memberships": dict(zip(PREFERENCE_TERMS, preference.tolist())),
        "active_rules": [
            {"rule": rule_id(i), "terms": rule_terms(i), "strength": float(strength),
             "consequent": float(model.rules.flat[i]), "contribution": float(contributions.flat[i])}
            for i, strength in enumerate(strengths.flat) if strength > 0
        ],
    }


def contrast(winner, alternate, alpha):
    """Decompose a scored margin and preserve signed route differences for other cases."""
    p, q = winner["predicted_risk"], alternate["predicted_risk"]
    result = {
        "compared_with": alternate["route"],
        "travel_time_minutes": winner["travel_time_minutes"] - alternate["travel_time_minutes"],
        "slack_minutes": winner["slack_minutes"] - alternate["slack_minutes"],
        "risk_pp": None if p is None or q is None else 100 * (p - q),
        "risk_relative_percent": None if p is None or q in (None, 0) else 100 * (p / q - 1),
    }
    if winner["score"] is None or alternate["score"] is None:
        return result
    left, right = (
        {rule["rule"]: rule["contribution"] for rule in route["active_rules"]}
        for route in (winner, alternate)
    )
    deltas = {key: (1 - alpha) * (left.get(key, 0) - right.get(key, 0))
              for key in sorted(left.keys() | right.keys())}
    comfort_delta = alpha * 100 * (winner.get("comfort_membership", 0) - alternate.get("comfort_membership", 0))
    return {**result, "score_gap": winner["score"] - alternate["score"],
            "rule_contribution_deltas": deltas, "comfort_score_delta": comfort_delta}


def describe_contrast(case):
    pair = case["contrast"]
    if pair is None:
        return case["explanations"]["E2"]
    winner, other = case["recommendation"], pair["compared_with"]
    risk_change = ("timing-risk difference unavailable" if pair["risk_pp"] is None
                   else f'{pair["risk_pp"]:+.3f} percentage points of estimated timing risk')
    change = (f'Route {winner} versus Route {other} has {pair["travel_time_minutes"]:+g} minutes of travel, '
              f'{pair["slack_minutes"]:+g} minutes of planned spare time and {risk_change}.')
    if "score_gap" not in pair:
        return change + " " + case["explanations"]["E2"]
    deltas = pair["rule_contribution_deltas"]
    positive = max(deltas, key=deltas.get)
    negative = min(deltas, key=deltas.get)
    parts = [change, f'The suitability score difference is {pair["score_gap"]:+.3f} points.']
    if deltas[positive] > 1e-12:
        parts.append(f"The largest positive difference is from {positive} ({deltas[positive]:+.3f} points).")
    if deltas[negative] < -1e-12:
        parts.append(f"The largest offset is from {negative} ({deltas[negative]:+.3f} points).")
    if case["context"] is not None:
        parts.append(f'The transfer comfort adjustment contributes {pair["comfort_score_delta"]:+.3f} points.')
    return " ".join(parts)


def render_explanations(case):
    status = case["status"]
    if status != "scored":
        if status == "no_scheduled_route":
            note = "No listed route has enough scheduled time to meet the standard transfer requirement."
        elif status == "no_context_eligible_route":
            note = "No listed route meets all of your required transfer-time and travel-time limits."
        else:
            note = ("Timing-risk estimates are unavailable for the eligible routes. "
                    "The fastest eligible route is shown as a fallback.")
        return dict.fromkeys(CONDITIONS, note)

    winner = next(r for r in case["routes"] if r["route"] == case["recommendation"])
    other = next((r for r in case["routes"] if r["route"] != winner["route"]), None)
    pair = case["contrast"]
    facts = (f'{winner["travel_time_minutes"]:g} min total · {risk_text(winner["predicted_risk"])} estimated risk · '
             f'{winner["slack_minutes"]:g} min planned spare time.')
    time_term = linguistic_term(winner["time_memberships"])
    risk_term = linguistic_term(winner["risk_memberships"])
    fuzzy_terms = f"The model describes the added time as {time_term} and the estimated risk as {risk_term}."
    if other is None:
        plain = "This is the only listed route with an available timing-risk estimate."
        return {"E0": facts, "E1": plain, "E2": f"{fuzzy_terms} {plain}"}

    dt, dr, ds = (pair[key] for key in ("travel_time_minutes", "risk_pp", "slack_minutes"))
    if case["context"] is not None:
        context = case["context"]
        facts += (f' Minimum {context["h_minutes"]:g} min · target {context["c_minutes"]:g} min.'
                  + (f' Budget +{context["D_minutes"]:g} min.' if context["D_minutes"] is not None else ""))

    if not other["eligible"]:
        signed = f"Route {other['route']}"
        limits = []
        if not other.get("meets_minimum", True):
            limits.append("falls below your required transfer buffer")
            facts += f' Route {other["route"]} spare time: {other["slack_minutes"]:g} min.'
        exceeds_budget = (not other.get("within_budget", True) and other["additional_minutes"] is not None)
        if exceeds_budget:
            limits.append("exceeds your extra travel-time budget")
            facts += f' Route {other["route"]} added time: {other["additional_minutes"]:g} min.'
        if not limits:
            limits.append("fails the standard transfer-time requirement")
        exclusion = f"{signed} " + " and ".join(limits) + "."
        plain = "This route meets your hard limits. " + exclusion
        fuzzy_reason = fuzzy_terms + " " + plain
        if exceeds_budget:
            buffer = (" It would provide more planned spare time."
                      if other["slack_minutes"] > winner["slack_minutes"] else "")
            plain = "This route meets your minimum buffer and fits your travel-time limit. " + exclusion + buffer
        elif winner.get("comfort_term") == "Tight":
            plain = ("This route meets your required transfer buffer but falls short of the buffer you would prefer. "
                     + exclusion)
            fuzzy_reason = fuzzy_terms + " This route meets your minimum but has a tight transfer buffer. " + exclusion
        return {"E0": facts + " Eligible routes: 1/2.", "E1": plain, "E2": fuzzy_reason}
    if dr is None:
        note = "An estimate is unavailable for the other route. A timing-risk difference cannot be calculated."
        return {"E0": facts + " " + note, "E1": note, "E2": fuzzy_terms + " " + note}

    facts += f" Change vs. {other['route']}: {dt:+g} min · {dr:+.3f} pp risk · {ds:+g} min spare."
    if dt == 0:
        time = "takes the same time"
    else:
        time = f"takes {abs(dt):g} minutes {'longer' if dt > 0 else 'less'}"
    risk = "about the same" if abs(dr) < 0.0005 else ("lower" if dr < 0 else "higher")
    if 0.0005 <= abs(dr) < 0.1:
        risk = "slightly " + risk
    tradeoff = f"Compared with Route {other['route']}, this route {time} and its estimated risk is {risk}."
    if case["context"] is not None:
        if winner["slack_minutes"] >= case["context"]["c_minutes"] > other["slack_minutes"]:
            return {
                "E0": facts,
                "E1": tradeoff + " Its planned spare time reaches your preferred transfer buffer.",
                "E2": fuzzy_terms + " Its comfortable transfer buffer adds to its fit compared with the other route.",
            }
    preference = next(term.lower() for term, degree in winner["preference_memberships"].items() if degree == 1)
    if pair.get("score_gap", 0) <= case["score_tolerance"]:
        reason = "The suitability scores tie within rounding tolerance, and scheduled time and the model's tie order resolve the choice."
    elif dt < 0 and winner["risk_memberships"] == other["risk_memberships"]:
        reason = f"Both risks have the same model categories. The {preference} rules favor the shorter trip."
    else:
        reason = f"The {preference} rules give this combination a higher fit."
    plain_reason = (" This balances trip length and reliability." if preference == "balanced" else
                    (" The lower estimate suits your preference for a reliable transfer." if dr < 0 else ""))
    return {"E0": facts, "E1": tradeoff + plain_reason, "E2": fuzzy_terms + " " + reason}


def evaluate_case(case_id, focus, source, routes, preference, numeric, fuzzy, profile=None, alpha=0):
    request = pd.DataFrame([{"request_id": case_id, "service_date": None, "request_time": None}])
    ranker = ContextRanker(routes.assign(request_id=case_id), request, numeric, fuzzy)
    model = Sugeno.from_config(fuzzy)
    table = ranker.pool.table
    value = fuzzy["preference_profiles"][preference]
    base = ranker.base_scores[preference]["F1"]
    if profile is None:
        attributes = None
        scores, picks = base, ranker.base_picks[preference]["F1"]
    else:
        attributes = ranker.context(profile)
        context_scores, context_picks = ranker.extend(attributes, profile, preference, 0, alpha, models=("F2",))
        scores, picks = context_scores["F2"], context_picks["F2"]

    evidence = []
    for i, row in enumerate(table.itertuples(index=False)):
        eligible = row.planned_slack_seconds >= 0 if profile is None else bool(attributes.context_eligible[i])
        probability = float(row.predicted_risk) if ranker.pool.supported[i] else None
        route = {
            "route": row.route_id, "station": row.station, "travel_time_minutes": row.travel_time_minutes,
            "slack_minutes": row.planned_slack_seconds / 60, "predicted_risk": probability, "eligible": eligible,
            "additional_minutes": float(row.additional_time_minutes) if np.isfinite(row.additional_time_minutes) else None,
            "score": float(scores[i]) if np.isfinite(scores[i]) else None,
        }
        if probability is not None:
            route.update(trace(model, route["additional_minutes"], probability, value))
            route["f1_score"] = float(base[i])
        if profile is not None:
            context = attributes.iloc[i]
            route.update(meets_minimum=bool(context.meets_minimum), within_budget=bool(context.within_time_budget),
                         comfort_membership=float(context.membership_comfortable), comfort_term=context.comfort_term,
                         personal_slack_minutes=float(context.personal_slack_minutes))
        evidence.append(route)

    chosen = int(picks[0])
    winner = evidence[chosen] if chosen >= 0 else None
    alternate = next((entry for entry in evidence if entry is not winner), None)
    status = ("no_context_eligible_route" if profile else "no_scheduled_route") if winner is None else (
        "scored" if winner["score"] is not None else "fastest_eligible_fallback")
    context = {"name": profile.name, **profile.parameters()} if profile else None
    result = {
        "id": case_id, "focus": focus, "source": source, "preference": preference, "model": "F2" if profile else "F1",
        "context": context, "alpha": alpha, "score_tolerance": fuzzy["score_tolerance"],
        "passenger_brief": PREFERENCES[preference] + transfer_need(context),
        "status": status, "recommendation": winner["route"] if winner else None,
        "routes": sorted(evidence, key=lambda route: route["route"]),
        "contrast": contrast(winner, alternate, alpha) if winner and alternate else None,
    }
    result["explanations"] = render_explanations(result)
    result["contrastive_explanation"] = describe_contrast(result)
    return result


def study_cases(candidates, original, numeric, fuzzy, context_config, profiles):
    case_routes = pd.DataFrame(original["routes"]).assign(transfer_id=None)
    cases = [evaluate_case(
        "C01", "Clear travel-time and risk trade-off",
        {"type": "archived_case", "path": "results/numeric_scoring/route_case_results.json",
         "section": original["source_section"]},
        case_routes, "reliability_first", numeric, fuzzy)]
    for case_id, focus, preference, scenario, request_id, a, b in CASE_INPUTS:
        route_ids = [request_id.split("-")[0] + "-" + suffix for suffix in (a, b)]
        subset = candidates.loc[candidates.request_id.eq(request_id) & candidates.route_id.isin(route_ids)].copy()
        if len(subset) != 2 or not subset.prediction_supported.all() or not subset.risk_model.eq("M2b").all():
            raise ValueError(f"Case {case_id} requires two frozen M2b routes")
        subset["route_id"] = subset.route_id.map(dict(zip(route_ids, ("A", "B"))))
        source = {"type": "simulation_on_archived_routes" if scenario else "archived_routes",
                  "path": "results/numeric_scoring/candidate_routes.parquet", "request": request_id,
                  "route_ids": dict(zip(("A", "B"), route_ids)), "experiment_b_profile": scenario}
        cases.append(evaluate_case(case_id, focus, source, subset, preference, numeric, fuzzy,
                                   profiles[scenario] if scenario else None, context_config["alpha"] if scenario else 0))
    return cases


def boundary_cases(original, numeric, fuzzy, context_config, profiles):
    routes = pd.DataFrame(original["routes"]).assign(transfer_id=None)
    missing = routes.assign(predicted_risk=np.nan, prediction_supported=False)
    partial = routes.copy()
    partial.loc[partial.route_id.eq("A"), ["predicted_risk", "prediction_supported"]] = (np.nan, False)
    profile = replace(profiles["P2"], h=6.001, D=3.999)
    return [
        evaluate_case("missing_risk", "All eligible estimates missing", {"type": "simulation"},
                      missing, "balanced", numeric, fuzzy),
        evaluate_case("partial_risk", "One eligible estimate missing", {"type": "simulation"},
                      partial, "balanced", numeric, fuzzy),
        evaluate_case("no_scheduled_route", "No scheduled eligible route", {"type": "simulation"},
                      routes.assign(planned_slack_seconds=-60), "balanced", numeric, fuzzy),
        evaluate_case("no_context_route", "No route satisfies both hard limits", {"type": "simulation"},
                      routes, "balanced", numeric, fuzzy, profile, context_config["alpha"]),
    ]
