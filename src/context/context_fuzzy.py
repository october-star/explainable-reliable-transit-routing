"""Fuzzy V2 suitability with the existing Sugeno score as its base."""

from math import isfinite

import numpy as np


def contextual_suitability(v1_score, comfort, alpha):
    if not isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be within [0, 1]")
    return (1 - alpha) * np.asarray(v1_score) + alpha * 100 * np.asarray(comfort)
