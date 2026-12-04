"""Product AND and weighted-average inference for a zero-order Sugeno model."""

from dataclasses import dataclass, replace

import numpy as np


TIME_TERMS = ("Short", "Moderate", "Long")
RISK_TERMS = ("Low", "Medium", "High")
PREFERENCE_TERMS = ("Time-first", "Balanced", "Reliability-first")


def partition(values, knots):
    """The left shoulder, center triangle and right shoulder form a partition of unity."""
    a, b, c = knots
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(knots).all() or not a < b < c:
        raise ValueError("Membership inputs must be finite and knots strictly ordered")
    left = np.clip((b - x) / (b - a), 0, 1)
    right = np.clip((x - b) / (c - b), 0, 1)
    return np.stack((left, 1 - left - right, right), axis=-1)


def validate_rules(rules):
    if (rules.shape != (3, 3, 3) or not np.isfinite(rules).all()
            or rules.min() < 0 or rules.max() > 100):
        raise ValueError("Require 27 finite singleton scores between 0 and 100")
    if (np.diff(rules, axis=1) > 0).any() or (np.diff(rules, axis=2) > 0).any():
        raise ValueError("Rule consequents must not increase with added time or higher risk")


@dataclass(frozen=True)
class Sugeno:
    additional_time_minutes: tuple
    risk_percent: tuple
    reliability_preference: tuple
    rules: np.ndarray

    def __post_init__(self):
        for knots in (self.additional_time_minutes, self.risk_percent, self.reliability_preference):
            partition(0.0, knots)
        rules = np.array(self.rules, dtype=float, copy=True)
        validate_rules(rules)
        rules.setflags(write=False)
        object.__setattr__(self, "rules", rules)

    @classmethod
    def from_config(cls, config):
        return cls(**{name: tuple(values) for name, values in config["knots"].items()}, rules=config["rules"])

    def memberships(self, additional_time, probability):
        time, risk = np.asarray(additional_time, dtype=float), np.asarray(probability, dtype=float)
        if time.shape != risk.shape or (time < 0).any() or ((risk < 0) | (risk > 1)).any():
            raise ValueError("Require consistent shapes, non-negative extra time and probabilities in [0, 1]")
        return partition(time, self.additional_time_minutes), partition(100 * risk, self.risk_percent)

    def preference(self, value):
        if not 0 <= value <= 1:
            raise ValueError("Reliability preference must be between 0 and 1")
        return partition(value, self.reliability_preference)

    def scores(self, time, risk, value, *, crisp=False):
        preference = self.preference(value)
        if crisp:
            return self.rules[preference.argmax(), time.argmax(axis=-1), risk.argmax(axis=-1)]
        layer = np.tensordot(preference, self.rules, axes=1)
        return np.einsum("...i,ij,...j->...", time, layer, risk)

    def trace(self, time, risk, value):
        preference = self.preference(value)
        weights = np.einsum("k,...i,...j->...kij", preference, time, risk)
        contributions = weights * self.rules
        return weights, contributions


def rule_terms(index):
    preference, time, risk = np.unravel_index(int(index), (3, 3, 3))
    return TIME_TERMS[time], RISK_TERMS[risk], PREFERENCE_TERMS[preference]


def rule_id(index):
    return f"R{int(index) + 1:02d}"


def sensitivity_models(model, settings):
    for axis, variants in settings["membership"].items():
        baseline = getattr(model, axis)
        for index, values in variants.items():
            for value in values:
                knots = list(baseline)
                knots[index] = value
                yield {"kind": "membership", "parameter": f"{axis}[{index}]",
                       "default_value": baseline[index], "perturbed_value": value}, replace(model, **{axis: tuple(knots)})

    for index, current in enumerate(model.rules.flat):
        for delta in (-settings["consequent_step"], settings["consequent_step"]):
            rules = model.rules.copy()
            rules.flat[index] = current + delta
            try:
                perturbed = replace(model, rules=rules)
            except ValueError:
                continue
            yield {"kind": "rule", "parameter": rule_id(index), "default_value": current,
                   "perturbed_value": current + delta}, perturbed
