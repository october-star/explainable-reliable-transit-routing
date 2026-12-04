"""Fit timing-risk models and score queries using only planned inputs."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .prepare_dataset import FEATURES


def slack_bin(slack, starts):
    return np.searchsorted(starts, slack, side="right") - 1


def empirical_survival(sorted_delays, slack):
    """Estimate P(L > slack), with observations equal to slack counted as feasible."""
    count = len(sorted_delays)
    return (count - np.searchsorted(sorted_delays, slack, side="right")) / count


def fit_variant(model, train, parameters):
    target = train.target.to_numpy(dtype=int)
    slack = train.planned_slack_seconds.to_numpy(dtype=int)
    baseline = float(target.mean())
    if model == "M0":
        return {"kind": "constant", "risk": baseline}
    if model == "M1":
        starts, strength = parameters["bin_starts_seconds"], parameters["prior_strength"]
        bins = slack_bin(slack, starts)
        counts = np.bincount(bins, minlength=len(starts))
        failures = np.bincount(bins[target == 1], minlength=len(starts))
        return {
            "kind": "bins", "starts": starts, "counts": counts.tolist(), "failures": failures.tolist(),
            "risk": ((failures + strength * baseline) / (counts + strength)).tolist(),
        }
    if model in ("M2a", "M2b"):
        minute = slack / 60
        center, scale = minute.mean(), minute.std()
        columns = [(minute - center) / scale]
        by_station = model == "M2b"
        if by_station:
            columns.append(train.station.eq("Olten").to_numpy(dtype=float))
        fit = LogisticRegression(C=parameters["C"], solver="lbfgs", max_iter=1000)
        fit.fit(np.column_stack(columns), target)
        coefficient = float(fit.coef_[0, 0] / scale)
        return {
            "kind": "logistic", "intercept": float(fit.intercept_[0] - coefficient * center),
            "slack_per_minute": coefficient, "olten_coefficient": float(fit.coef_[0, 1]) if by_station else 0.0,
        }
    if model == "M3a":
        return {"kind": "ecdf", "delays": sorted(map(int, train.net_transfer_delay_seconds))}
    if model == "M3b":
        return {"kind": "station_ecdf", "delays": {
            str(station): sorted(map(int, group.net_transfer_delay_seconds)) for station, group in train.groupby("station")
        }}
    raise ValueError(f"Unknown variant: {model}")


def training_support(train):
    return {
        str(station): [int(group.planned_slack_seconds.min()), int(group.planned_slack_seconds.max())]
        for station, group in train.groupby("station")
    }


def score_queries(model, support, queries):
    """Use the shared station-specific training envelope for every variant."""
    features = queries.loc[:, list(FEATURES)]
    slack = features.planned_slack_seconds.to_numpy(dtype=float, na_value=np.nan)
    masks = {
        station: features.station.eq(station).fillna(False).to_numpy(dtype=bool) & (slack >= lo) & (slack <= hi)
        for station, (lo, hi) in support.items()
    }
    supported = np.logical_or.reduce(list(masks.values()))
    risk = np.full(len(queries), np.nan)
    fallback = np.zeros(len(queries), dtype=bool)
    kind = model["kind"]
    if kind == "constant":
        risk[supported] = model["risk"]
    elif kind == "bins":
        bins = slack_bin(slack[supported], model["starts"])
        risk[supported] = np.asarray(model["risk"])[bins]
        fallback[supported] = np.asarray(model["counts"])[bins] == 0
    elif kind == "logistic":
        risk[supported] = expit(
            model["intercept"] + model["slack_per_minute"] * slack[supported] / 60
            + model["olten_coefficient"] * masks["Olten"][supported]
        )
    elif kind == "ecdf":
        risk[supported] = empirical_survival(model["delays"], slack[supported])
    elif kind == "station_ecdf":
        for station, mask in masks.items():
            risk[mask] = empirical_survival(model["delays"][station], slack[mask])
    else:
        raise ValueError(f"Unknown model representation: {kind}")
    return risk, supported, fallback
