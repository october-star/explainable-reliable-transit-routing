"""Pareto dominance on known time and timing risk."""

import numpy as np


def dominated_routes(routes):
    """Return dominance flags only for candidates with supported risk."""
    if not routes:
        return {}
    time = np.array([r["travel_time_minutes"] for r in routes])
    risk = np.array([r["predicted_risk"] for r in routes])
    dominated = ((time[:, None] <= time) & (risk[:, None] <= risk)
                 & ((time[:, None] < time) | (risk[:, None] < risk))).any(axis=0)
    return {r["route_id"]: bool(flag) for r, flag in zip(routes, dominated)}
