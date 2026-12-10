"""Audit Dataset V2 outcomes, support coverage and exclusion time costs."""

import numpy as np
import pandas as pd

from src.risk.models import score_queries
from src.risk.prepare_dataset import TIMING_LABELS

LABELS = (*TIMING_LABELS, "cancelled", "skipped_stop", "unknown")
SUPPORT_REASONS = ("supported", "station_outside_training_support", "missing_planned_slack",
                   "below_training_slack_minimum", "above_training_slack_maximum")
PREDICTION = ["predicted_risk", "prediction_supported", "prediction_support_reason"]
PARTITIONS = ("all", "reference_test", "external_test")


def predict_events(events, artifact):
    bounds = artifact["support_seconds"]
    slack = events.planned_slack_seconds.to_numpy(dtype=float)
    lower = events.station.map({station: pair[0] for station, pair in bounds.items()}).to_numpy(dtype=float)
    upper = events.station.map({station: pair[1] for station, pair in bounds.items()}).to_numpy(dtype=float)
    risk, supported, _ = score_queries(artifact["selected_model"], bounds, events)
    reason = np.select(
        [np.isnan(lower), ~np.isfinite(slack), slack < lower, slack > upper],
        SUPPORT_REASONS[1:], default="supported",
    )
    if not np.array_equal(reason == "supported", supported) or not np.array_equal(np.isfinite(risk), supported):
        raise ValueError("Support reason and frozen model output disagree")
    return events.assign(predicted_risk=risk, prediction_supported=supported,
                         prediction_support_reason=reason, risk_model=artifact["selected_variant"],
                         risk_model_version=artifact["version"])


def annotate_requests(requests, candidates):
    by_request = candidates.groupby("request_id", sort=False)
    supported = by_request.prediction_supported.sum()
    fastest = candidates.sort_values(["travel_time_seconds", "route_id"], kind="stable").drop_duplicates("request_id")
    fastest = fastest.set_index("request_id")
    min_supported_time = candidates.loc[candidates.prediction_supported].groupby("request_id").travel_time_seconds.min()
    supported_count = requests.request_id.map(supported).fillna(0).astype(int)
    fastest_supported = requests.request_id.map(fastest.prediction_supported).astype("boolean")
    fastest_time = requests.request_id.map(fastest.travel_time_seconds)
    fastest_supported_time = requests.request_id.map(min_supported_time)
    eligible = requests.candidate_count
    coverage = np.select([eligible.eq(0), supported_count.eq(0), eligible.eq(supported_count)],
                         ["no_candidates", "none", "full"], default="partial")
    return requests.assign(eligible_count=eligible, supported_count=supported_count,
                           unsupported_count=eligible - supported_count, coverage_status=coverage,
                           fastest_route_id=requests.request_id.map(fastest.route_id),
                           fastest_prediction_supported=fastest_supported,
                           fastest_travel_time_minutes=fastest_time / 60,
                           fastest_supported_travel_time_minutes=fastest_supported_time / 60,
                           exclusion_time_cost_minutes=(fastest_supported_time - fastest_time) / 60)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mean(values):
    return float(values.mean()) if values.notna().any() else None


def label_counts(rows):
    counts = rows.label.value_counts()
    timing = rows.label.isin(TIMING_LABELS)
    shortfall = rows.label.eq("insufficient_time")
    supported = rows.prediction_support_reason.eq("supported")
    known = len(rows) - int(counts.get("unknown", 0))
    n_od_only = int(rows.od_memberships.eq(1).sum())
    return {"n_events": len(rows), "n_cross_od_shared": len(rows) - n_od_only,
            "n_od_exclusive": n_od_only,
            "n_strict_pairs": int(rows.matched.sum()), "n_timing_labelled": int(timing.sum()), "n_known": known,
            "n_timing_labelled_supported": int((timing & supported).sum()),
            "n_insufficient_time_supported": int((shortfall & supported).sum()),
            "n_insufficient_time_unsupported": int((shortfall & ~supported).sum()),
            "n_insufficient_time_below_support_minimum": int(
                (shortfall & rows.prediction_support_reason.eq("below_training_slack_minimum")).sum()
            ),
            **{f"n_{label}": int(counts.get(label, 0)) for label in LABELS},
            "timing_label_coverage": ratio(int(timing.sum()), len(rows)),
            "historical_label_coverage": ratio(known, len(rows))}


def transfer_counts(rows):
    counts = rows.prediction_support_reason.value_counts()
    supported = int(rows.prediction_supported.sum())
    return {"metric_level": "event", "n_events": len(rows), "n_supported_events": supported,
            "n_unsupported_events": len(rows) - supported,
            "event_prediction_coverage": ratio(supported, len(rows)),
            **{f"n_{reason}": int(counts.get(reason, 0)) for reason in SUPPORT_REASONS[1:]}}


def request_counts(rows):
    eligible = int(rows.eligible_count.gt(0).sum())
    any_supported = int(rows.supported_count.gt(0).sum())
    full = int(rows.coverage_status.eq("full").sum())
    fastest = int(rows.fastest_prediction_supported.sum())
    penalties = rows.exclusion_time_cost_minutes
    nonzero = penalties.loc[penalties.gt(0)]
    return {"metric_level": "request", "n_requests": len(rows), "n_eligible_requests": eligible,
            "n_empty_requests": len(rows) - eligible, "n_requests_any_supported": any_supported,
            "n_requests_fully_supported": full, "n_requests_no_supported_candidate": eligible - any_supported,
            "n_fastest_supported_requests": fastest, "n_excluded_candidate_memberships": int(rows.unsupported_count.sum()),
            "any_supported_request_coverage": ratio(any_supported, len(rows)),
            "any_supported_among_eligible": ratio(any_supported, eligible),
            "full_request_prediction_coverage": ratio(full, len(rows)),
            "fastest_prediction_coverage": ratio(fastest, eligible),
            "n_requests_positive_exclusion_cost": len(nonzero),
            "mean_exclusion_cost_minutes": mean(penalties),
            "mean_exclusion_cost_if_positive_minutes": mean(nonzero),
            "p95_exclusion_cost_minutes": float(penalties.quantile(0.95)) if penalties.notna().any() else None}


def audit_tables(planned, history, mapping, requests, ods, stations):
    totals, coverage = [], []
    observed = history.merge(mapping.groupby("transfer_id").size().rename("od_memberships"),
                             on="transfer_id", validate="one_to_one").merge(
        planned[["transfer_id", "prediction_support_reason"]], on="transfer_id", validate="one_to_one",
    )
    for split in PARTITIONS:
        dates = planned if split == "all" else planned.loc[planned.split.eq(split)]
        labels = observed.loc[observed.transfer_id.isin(dates.transfer_id)]
        scopes = [("all", dates)] + [
            (od, dates.loc[dates.transfer_id.isin(mapping.loc[mapping.od_id.eq(od), "transfer_id"])]) for od in ods
        ]
        for od, planned_od in scopes:
            for station in ["all", *stations]:
                subset = planned_od if station == "all" else planned_od.loc[planned_od.station.eq(station)]
                keys = {"split": split, "od_id": od, "station": station}
                coverage.append({**keys, **transfer_counts(subset)})
                totals.append({**keys, **label_counts(labels.loc[labels.transfer_id.isin(subset.transfer_id)])})
        subset = requests if split == "all" else requests.loc[requests.split.eq(split)]
        for od in ["all", *ods]:
            scope = subset if od == "all" else subset.loc[subset.od_id.eq(od)]
            coverage.append({"split": split, "od_id": od, "station": "all", **request_counts(scope)})
    return pd.DataFrame(coverage), pd.DataFrame(totals)
