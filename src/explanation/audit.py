"""Audit the archived F1 recommendations and the Experiment C study/boundary cases."""

import numpy as np
import pandas as pd

from src.scoring.fuzzy.inference import RISK_TERMS, TIME_TERMS, Sugeno, rule_id

from .stimuli import CONDITIONS, RISK_NOTE, linguistic_term

CHECKS = ("time_semantics", "risk_semantics", "preference", "rule", "contribution",
          "ranking", "contrast", "uncertainty", "context", "fallback")
KEYS = ["request_id", "preference_profile", "route_id"]
GROUP = KEYS[:2]
EPSILON = 1e-12


def close(left, right):
    return np.isclose(left, right, atol=EPSILON, rtol=0)


def reduction(deltas, keys, largest):
    """Name a signed contribution only when a rule actually changes the margin that way."""
    index = deltas.argmax(axis=1) if largest else deltas.argmin(axis=1)
    value = deltas[np.arange(len(deltas)), index]
    return np.where(value > EPSILON if largest else value < -EPSILON, np.array(keys)[index], None)


def audit_archived(scores, traces, recommendations, config):
    model = Sugeno.from_config(config)
    selected = recommendations.loc[recommendations.policy.str.startswith("F1_")].copy()
    expected_rows = config["expected_test"]["requests"] * len(config["preference_profiles"])
    if len(selected) != expected_rows or selected.duplicated(GROUP).any():
        raise ValueError("The archived F1 recommendations do not cover every frozen request and preference")
    if not selected.coverage_status.eq("full").all() or not selected.suitability.notna().all():
        raise ValueError("The frozen archive is expected to have full risk coverage")
    ranked = scores.loc[scores.fuzzy_rank.notna()]
    second = ranked.loc[ranked.fuzzy_rank.eq(2), GROUP + ["route_id"]]
    pairs = selected.merge(second.rename(columns={"route_id": "alternate_id"}), on=GROUP, how="left",
                           validate="one_to_one")
    winner = ranked.set_index(KEYS).loc[pd.MultiIndex.from_frame(pairs[KEYS])]
    has_alt = pairs.alternate_id.notna().to_numpy()
    alternative_keys = pairs[KEYS].copy()
    alternative_keys.loc[has_alt, "route_id"] = pairs.loc[has_alt, "alternate_id"]
    alternate = ranked.set_index(KEYS).loc[pd.MultiIndex.from_frame(alternative_keys)]

    ids = [rule_id(i) for i in range(model.rules.size)]
    pivot = traces.pivot(index=KEYS, columns="rule_id", values=["strength", "weighted_contribution"])
    columns = pd.MultiIndex.from_product([["strength", "weighted_contribution"], ids])
    pivot = pivot.reindex(columns=columns).fillna(0)
    w_strength, w_contrib = np.split(pivot.loc[winner.index].to_numpy(), 2, axis=1)
    a_strength, a_contrib = np.split(pivot.loc[alternate.index].to_numpy(), 2, axis=1)
    values = pairs.preference_profile.map(config["preference_profiles"]).to_numpy()

    def membership_evidence(route, strengths):
        time, risk = model.memberships(route.additional_time_minutes, route.predicted_risk)
        stored_time = route[[f"time_membership_{term.lower()}" for term in TIME_TERMS]]
        stored_risk = route[[f"risk_membership_{term.lower()}" for term in RISK_TERMS]]
        preference = np.stack([model.preference(value) for value in config["preference_profiles"].values()])
        preference = preference[pd.Categorical(pairs.preference_profile, config["preference_profiles"]).codes]
        expected = np.einsum("nk,ni,nj->nkij", preference, time, risk).reshape(strengths.shape)
        return close(time, stored_time).all(axis=1), close(risk, stored_risk).all(axis=1), expected

    w_time, w_risk, w_expected = membership_evidence(winner, w_strength)
    a_time, a_risk, a_expected = membership_evidence(alternate, a_strength)
    base_rules = model.rules.ravel()
    margin = winner.fuzzy_suitability.to_numpy() - alternate.fuzzy_suitability.to_numpy()
    reconstructed = (w_contrib - a_contrib).sum(axis=1)
    dt = winner.travel_time_minutes.to_numpy() - alternate.travel_time_minutes.to_numpy()
    dr = 100 * (winner.predicted_risk.to_numpy() - alternate.predicted_risk.to_numpy())
    ds = (winner.planned_slack_seconds.to_numpy() - alternate.planned_slack_seconds.to_numpy()) / 60
    dominant = np.array(ids)[w_strength.argmax(axis=1)]
    largest_own = np.array(ids)[w_contrib.argmax(axis=1)]
    driver = reduction(w_contrib - a_contrib, ids, True)
    offset = reduction(w_contrib - a_contrib, ids, False)
    saved_alt = alternate.reset_index()
    actual_alt_max = (ranked.merge(pairs[KEYS].assign(_winner=True), on=KEYS, how="left")
                      .loc[lambda rows: rows._winner.isna()]
                      .groupby(GROUP).fuzzy_suitability.max()
                      .reindex(pd.MultiIndex.from_frame(pairs[GROUP])).to_numpy())
    stored_risk = pairs.predicted_risk.to_numpy()
    stored_time = pairs.travel_time_minutes.to_numpy()
    stored_slack = pairs.planned_slack_seconds.to_numpy()
    scores_match = (close(w_contrib.sum(axis=1), winner.fuzzy_suitability.to_numpy())
                    & close(a_contrib.sum(axis=1), alternate.fuzzy_suitability.to_numpy()))
    result = pd.DataFrame({
        "population": "frozen_F1", "case_id": pairs.request_id, "preference": pairs.preference_profile,
        "recommendation": pairs.route_id, "alternate": pairs.alternate_id,
        "status": "scored", "time_semantics": w_time & a_time, "risk_semantics": w_risk & a_risk,
        "preference_ok": close(values, pairs.reliability_preference)
        & close(values, winner.reliability_preference.to_numpy())
        & close(values, alternate.reliability_preference.to_numpy()),
        "rule": close(w_expected, w_strength).all(axis=1) & close(a_expected, a_strength).all(axis=1)
        & (dominant == pairs.dominant_rule.to_numpy()) & (dominant == winner.dominant_rule.to_numpy())
        & (w_strength.max(axis=1) > 0) & close(w_strength.max(axis=1), pairs.dominant_rule_strength),
        "contribution": scores_match & close(w_strength * base_rules, w_contrib).all(axis=1)
        & close(a_strength * base_rules, a_contrib).all(axis=1),
        "ranking": close(winner.fuzzy_suitability.to_numpy(), pairs.suitability)
        & winner.fuzzy_rank.eq(1).to_numpy(dtype=bool) & winner.is_recommended.to_numpy()
        & (margin >= -config["score_tolerance"])
        & (~has_alt | (saved_alt.fuzzy_suitability.to_numpy() >= actual_alt_max - config["score_tolerance"])),
        "contrast": pd.array(
            np.where(has_alt, close(margin, reconstructed)
                     & close(dt, stored_time - saved_alt.travel_time_minutes.to_numpy())
                     & close(dr, 100 * (stored_risk - saved_alt.predicted_risk.to_numpy()))
                     & close(ds, (stored_slack - saved_alt.planned_slack_seconds.to_numpy()) / 60), None),
            dtype="boolean"),
        "uncertainty": pairs.explanation.str.contains("predicted timing risk", regex=False, na=False)
        & ~pairs.explanation.str.contains(r"guarantee|risk.free|will succeed|certain success", case=False, regex=True, na=True),
        "context": None, "fallback": None,
        "delta_time_min": np.where(has_alt, dt, np.nan), "delta_risk_pp": np.where(has_alt, dr, np.nan),
        "delta_slack_min": np.where(has_alt, ds, np.nan), "score_gap": np.where(has_alt, margin, np.nan),
        "margin_error": np.where(has_alt, abs(margin - reconstructed), np.nan),
        "strongest_rule": dominant, "largest_own_contribution_rule": largest_own,
        "largest_positive_delta_rule": np.where(has_alt, driver, None),
        "largest_negative_delta_rule": np.where(has_alt, offset, None),
    })
    return result.rename(columns={"preference": "preference_profile", "preference_ok": "preference"})


def audit_stimulus(case, model, config, expected):
    """Check the generated claims against source values and an expected choice/status."""
    routes = {route["route"]: route for route in case["routes"]}
    winner = routes.get(case["recommendation"])
    scores = [route["score"] for route in routes.values() if route["score"] is not None]
    scored = [route for route in routes.values() if route.get("active_rules")]
    value = config["preference_profiles"][case["preference"]]
    result = dict.fromkeys(CHECKS)
    text = case["explanations"]["E2"]
    if scored:
        expected_terms = [model.memberships(r["additional_minutes"], r["predicted_risk"]) for r in scored]
        for i, axis in enumerate(("time", "risk")):
            result[f"{axis}_semantics"] = all(
                close(list(route[f"{axis}_memberships"].values()), terms[i]).all()
                for route, terms in zip(scored, expected_terms)
            )
            if winner and winner.get("active_rules"):
                label = linguistic_term(winner[f"{axis}_memberships"])
                phrase = ("added time as " if axis == "time" else "estimated risk as ") + label
                result[f"{axis}_semantics"] &= phrase in text
        pref = model.preference(value)
        result["preference"] = all(close(list(r["preference_memberships"].values()), pref).all() for r in scored)
        rule_checks = []
        score_checks = []
        for route, (time, risk) in zip(scored, expected_terms):
            weights, values = model.trace(time, risk, value)
            active = {entry["rule"]: entry for entry in route["active_rules"]}
            rule_checks.append(len(active) == np.count_nonzero(weights) and all(
                key in active and close(active[key]["strength"], weight) and close(active[key]["contribution"], contribution)
                for i, (weight, contribution) in enumerate(zip(weights.flat, values.flat)) if weight > 0
                for key in [rule_id(i)]))
            f1 = sum(entry["contribution"] for entry in active.values())
            final = (1 - case["alpha"]) * f1 + case["alpha"] * 100 * route.get("comfort_membership", 0)
            score_checks.append(bool(close(f1, route["f1_score"])) and
                                (route["score"] is None or bool(close(final, route["score"]))))
        result["rule"] = all(rule_checks)
        result["contribution"] = all(score_checks)

    result["ranking"] = (case["recommendation"], case["status"]) == expected and (
        not scores or (winner is not None and winner["score"] >= max(scores) - case["score_tolerance"]))
    pair = case["contrast"]
    if pair:
        alternate = routes[pair["compared_with"]]
        p, q = winner["predicted_risk"], alternate["predicted_risk"]
        result["contrast"] = all(
            close(pair[key], winner[field] - alternate[field])
            for key, field in (("travel_time_minutes", "travel_time_minutes"), ("slack_minutes", "slack_minutes"))
        )
        result["contrast"] &= (pair["risk_pp"] is None if p is None or q is None
                               else bool(close(pair["risk_pp"], 100 * (p - q))))
        result["contrast"] &= (pair["risk_relative_percent"] is None if p is None or q in (None, 0)
                               else bool(close(pair["risk_relative_percent"], 100 * (p / q - 1))))
        if "score_gap" in pair:
            result["contrast"] &= bool(
                close(pair["score_gap"], winner["score"] - alternate["score"])
                and close(pair["score_gap"], sum(pair["rule_contribution_deltas"].values()) + pair["comfort_score_delta"])
            )
            result["contrast"] &= f'{pair["score_gap"]:+.3f} points' in case["contrastive_explanation"]
    result["uncertainty"] = ("assuming trains run" in RISK_NOTE and "excludes cancellations" in RISK_NOTE
                             and all(not any(word in explanation.casefold()
                                             for word in ("guaranteed", "risk-free", "will succeed", "zero risk"))
                                     for explanation in case["explanations"].values()))
    context = case["context"]
    if context:
        h, c, budget = (context[k] for k in ("h_minutes", "c_minutes", "D_minutes"))
        result["context"] = all(
            r["meets_minimum"] == (r["slack_minutes"] >= h)
            and r["within_budget"] == (r["additional_minutes"] is not None
                                       and (budget is None or r["additional_minutes"] <= budget + 1e-9))
            and r["eligible"] == (r["meets_minimum"] and r["within_budget"])
            and close(r["personal_slack_minutes"], r["slack_minutes"] - h)
            and close(r["comfort_membership"], np.clip((r["slack_minutes"] - h) / (c - h), 0, 1)
                      if c > h else float(r["slack_minutes"] >= h))
            for r in routes.values()
        ) and (winner is None or winner["eligible"])
        result["context"] &= f"at least {h:g} minutes" in case["passenger_brief"]
        result["context"] &= f"prefer {c:g} minutes" in case["passenger_brief"]
        if budget is not None:
            result["context"] &= f"at most {budget:g} extra minutes" in case["passenger_brief"]
    if case["id"] in ("missing_risk", "partial_risk", "no_scheduled_route", "no_context_route"):
        phrasing = {"missing_risk": "fastest eligible route", "partial_risk": "difference cannot be calculated",
                    "no_scheduled_route": "No listed route", "no_context_route": "No listed route"}[case["id"]]
        result["fallback"] = result["ranking"] and all(phrasing in case["explanations"][condition]
                                                       for condition in CONDITIONS)
    return {"case_id": case["id"], "preference_profile": case["preference"], "recommendation": case["recommendation"],
            "alternate": pair["compared_with"] if pair else None, "status": case["status"], **result,
            "delta_time_min": pair["travel_time_minutes"] if pair else None,
            "delta_slack_min": pair["slack_minutes"] if pair else None,
            "delta_risk_pp": pair["risk_pp"] if pair else None,
            "score_gap": pair.get("score_gap") if pair else None}


def tally(frame):
    checked = frame.loc[:, CHECKS].astype("boolean")
    passed = int(checked.fillna(True).all(axis=1).sum())
    return {
        "rows": len(frame), "all_applicable_checks_pass": passed, "fidelity_ratio": passed / len(frame),
        "checks": {
            key: {"evaluated": int(values.notna().sum()), "errors": int(values.eq(False).sum())}
            for key, values in checked.items()
        },
    }
