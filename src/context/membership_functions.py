"""Personal transfer-time terms over scheduled surplus above the GTFS minimum."""

import numpy as np


def comfort_membership(slack_minutes, profile, *, crisp=False):
    slack = np.asarray(slack_minutes, dtype=float)
    if crisp or profile.c == profile.h:
        return (slack >= profile.c).astype(float)
    return np.clip((slack - profile.h) / (profile.c - profile.h), 0, 1)


def comfort_terms(slack_minutes, profile):
    """Return the Insufficient, Tight and Comfortable degrees, in that order."""
    insufficient = np.asarray(slack_minutes) < profile.h
    comfortable = comfort_membership(slack_minutes, profile)
    tight = np.where(insufficient, 0, 1 - comfortable)
    return insufficient.astype(float), tight, comfortable
