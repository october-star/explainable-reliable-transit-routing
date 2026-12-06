"""Hypothetical passenger requirements, measured in minutes."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PassengerProfile:
    name: str
    h: float
    c: float
    D: float | None

    def __post_init__(self):
        if not (isfinite(self.h) and isfinite(self.c) and 0 <= self.h <= self.c):
            raise ValueError("Require finite requirements with 0 <= h <= c")
        if self.D is not None and (not isfinite(self.D) or self.D < 0):
            raise ValueError("The time budget must be finite and non-negative or null")

    def parameters(self):
        return {"h_minutes": self.h, "c_minutes": self.c, "D_minutes": self.D}


def load_profiles(config):
    return {key: PassengerProfile(**values) for key, values in config["scenarios"].items()}
