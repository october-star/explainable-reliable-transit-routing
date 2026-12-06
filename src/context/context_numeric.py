"""Numeric V2 generalized cost in equivalent minutes."""

from math import isfinite

import numpy as np


def contextual_cost(v1_cost, comfort, eta):
    if not isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and non-negative")
    return np.asarray(v1_cost) + eta * (1 - np.asarray(comfort))
