"""Pre-trip transfer requirements and the joint time/risk/comfort Pareto check."""

import numpy as np
import pandas as pd

from .membership_functions import comfort_terms


def personal_transfer(slack_seconds, additional_time_minutes, profile):
    slack = np.asarray(slack_seconds, dtype=float) / 60
    personal_slack = slack - profile.h
    insufficient, tight, comfortable = comfort_terms(slack, profile)
    within_budget = np.isfinite(additional_time_minutes)
    if profile.D is not None:
        # Minute differences are derived from scheduled seconds. Allow for float subtraction error at equality.
        within_budget &= additional_time_minutes <= profile.D + 1e-9
    return pd.DataFrame({
        "personal_slack_minutes": personal_slack,
        "meets_minimum": insufficient == 0,
        "within_time_budget": within_budget,
        "context_eligible": (insufficient == 0) & within_budget,
        "membership_insufficient": insufficient,
        "membership_tight": tight,
        "membership_comfortable": comfortable,
        "comfort_term": np.select([insufficient > 0, comfortable >= tight],
                                  ["Insufficient", "Comfortable"], default="Tight"),
    })


def pareto_flags(pool, attributes):
    """Audit only hard-eligible, risk-supported routes against their shared choice set."""
    eligible = attributes.context_eligible.to_numpy()
    comfort = attributes.membership_comfortable.to_numpy()
    times = pool.table.travel_time_minutes.to_numpy()
    risks = pool.table.predicted_risk.to_numpy()
    dominated = np.full(len(pool.table), None, dtype=object)
    for block in pool.blocks:
        indices = block[eligible[block]]
        # Minimize time, risk and comfort shortfall. At least one axis must improve.
        values = np.column_stack((times[indices], risks[indices], 1 - comfort[indices]))
        better = values[:, None, :] < values
        no_worse = values[:, None, :] <= values
        dominated[indices] = (no_worse.all(axis=2) & better.any(axis=2)).any(axis=0)
    return pd.array(dominated, dtype="boolean")
