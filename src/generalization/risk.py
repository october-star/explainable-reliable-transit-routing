"""Evaluate the frozen V1 risk models on unique historical transfer events."""

import json

import numpy as np
import pandas as pd

from src.risk.evaluate import calibration_rows, day_bootstrap, probability_metrics, test_predictions
from src.risk.models import fit_variant, score_queries, training_support
from src.risk.prepare_dataset import FEATURES, ROOT, prepare_dataset, split_dataset, validate_timing_labels

LABELS = ("feasible", "insufficient_time", "cancelled", "not_stopping", "unknown")
TIMING = {"feasible", "insufficient_time"}


def frozen_variants(config, artifact):
    rows = prepare_dataset(ROOT / config["dataset"], config)
    train = split_dataset(rows, config["splits"])["train"].dropna(subset=["target"])
    if {key: list(value) for key, value in training_support(train).items()} != artifact["support_seconds"]:
        raise ValueError("Reconstructed V1 training support does not match the frozen model")
    parameters = pd.read_csv(ROOT / "results/risk_estimation/model_comparison.csv").set_index("model").parameters
    variants = {}
    for name in config["model_order"]:
        model = (artifact["selected_model"] if name == artifact["selected_variant"]
                 else fit_variant(name, train, json.loads(parameters[name])))
        variants[name] = model
    return variants


def day_means(days, values, settings):
    data = pd.DataFrame({"day": days, "value": values}).dropna(subset=["value"])
    if data.day.nunique() < 2:
        return None, None
    per_day = data.groupby("day").value.agg(["sum", "count"])
    draws = np.random.default_rng(settings["seed"]).integers(
        len(per_day), size=(settings["draws"], len(per_day))
    )
    means = per_day["sum"].to_numpy()[draws].sum(axis=1) / per_day["count"].to_numpy()[draws].sum(axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def compare_od_skill(predictions, settings):
    """Compare Brier gains using the same sampled calendar days for both ODs."""
    comparison = []
    for original, new in (("D-E1", "D-E3"), ("D-E2", "D-E4")):
        population = predictions.loc[
            predictions.group.isin([original, new]) & predictions.used_for_evaluation
        ].copy()
        population["brier_gain"] = ((population.M0_risk - population.target) ** 2
                                    - (population.M2b_risk - population.target) ** 2).astype(float)
        for scope in ("all", "od_only"):
            domain = population if scope == "all" else population.loc[population.event_overlap.eq(scope)]
            if not {original, new}.issubset(domain.group.unique()):
                continue
            per_day = domain.groupby(["service_date", "group"]).brier_gain.agg(["sum", "count"]).unstack(fill_value=0)
            sums = per_day["sum"][[original, new]].to_numpy()
            sizes = per_day["count"][[original, new]].to_numpy()
            original_gain, new_gain = sums.sum(axis=0) / sizes.sum(axis=0)
            low, high = None, None
            if len(per_day) > 1:
                draws = np.random.default_rng(settings["seed"]).integers(
                    len(per_day), size=(settings["draws"], len(per_day))
                )
                denominators = sizes[draws].sum(axis=1)
                usable = (denominators > 0).all(axis=1)
                estimates = sums[draws[usable]].sum(axis=1) / denominators[usable]
                if len(estimates):
                    low, high = np.quantile(estimates[:, 1] - estimates[:, 0], [0.025, 0.975])
            comparison.append({
                "reference_group": original, "new_od_group": new, "event_scope": scope,
                "n_calendar_days": len(per_day), "n_events_original": int(sizes[:, 0].sum()),
                "n_events_new_od": int(sizes[:, 1].sum()), "brier_gain_original": original_gain,
                "brier_gain_new_od": new_gain, "brier_gain_delta_new_minus_original": new_gain - original_gain,
                "brier_gain_delta_ci_low": low, "brier_gain_delta_ci_high": high,
            })
    return pd.DataFrame(comparison)


def annotate_overlap(history):
    """Keep the OD memberships and check shared event attributes before deduplication."""
    if history.duplicated(["origin", "destination", "transfer_id"]).any():
        raise ValueError("An OD must contain one record per scheduled transfer")
    identity = ["service_date", "station", "gtfs_feed_version", "planned_slack_seconds",
                "min_transfer_seconds", "planned_arrival", "planned_departure",
                "label", "realized_slack_seconds"]
    groups = history.groupby("transfer_id")
    if groups[identity].nunique(dropna=False).gt(1).any().any():
        raise ValueError("A shared transfer disagrees across origins")
    return history.assign(event_overlap=np.where(groups.origin.transform("size").gt(1), "shared", "od_only"))


def count_events(rows, supported=None):
    counts = rows.label.value_counts()
    result = {"n_days": int(rows.service_date.nunique()), "n_scheduled": len(rows),
              "n_matched": int(rows.matched.sum()), "n_labelled": int(rows.label.isin(TIMING).sum()),
              "n_days_with_shortfall": int(rows.loc[rows.label.eq("insufficient_time"), "service_date"].nunique()),
              **{f"n_{name}": int(counts.get(name, 0)) for name in LABELS}}
    if supported is not None:
        result["n_prediction_supported"] = int(np.sum(supported))
    return result


def evaluate_risk(history, variants, support, settings):
    rows = validate_timing_labels(history)
    if not rows.transfer_id.is_unique:
        raise ValueError("Risk evaluation needs unique transfer events")
    queries = rows.loc[:, list(FEATURES)]
    scores = {name: score_queries(model, support, queries) for name, model in variants.items()}
    common = rows.target.notna().to_numpy() & np.logical_and.reduce([value[1] for value in scores.values()])
    predicted = test_predictions(rows, scores, common)
    predicted["event_overlap"] = rows.event_overlap
    departure_hour = rows.planned_departure.str.split(":").str[0].astype(int)
    rows["time_band"] = np.select(
        [departure_hour.between(6, 8), departure_hour.between(16, 18)], ["06–09", "16–19"], default="other")
    rows["day_type"] = np.where(rows.service_date.dt.dayofweek >= 5, "weekend", "weekday")
    rows["slack_band"] = pd.cut(rows.planned_slack_seconds, [-1, 299, 599, 1199, 1799, np.inf],
                                labels=["0–<5", "5–<10", "10–<20", "20–<30", "30+"]).astype(str)

    scopes = [("all", "all", rows)]
    for axis in ("event_overlap", "station", "service_date", "day_type", "time_band", "slack_band"):
        scopes.extend((axis, str(key), subset) for key, subset in rows.groupby(axis, sort=True))
    metrics, calibration, audit = [], [], []
    for axis, level, scope in scopes:
        ix = scope.index.to_numpy()
        included = ix[common[ix]]
        target = rows.loc[included, "target"].to_numpy(dtype=int)
        predictions = {name: risk[included] for name, (risk, _, _) in scores.items()}
        days = rows.loc[included, "service_date"].to_numpy()
        intervals = (day_bootstrap(days, target, predictions, settings["bootstrap"])
                     if len(np.unique(days)) > 1 else {})
        baseline = np.mean((predictions["M0"] - target) ** 2) if len(target) else None
        counts = count_events(scope, scores["M2b"][1][ix])
        audit.append({"axis": axis, "level": level, **counts})
        for name, (_, supported, fallback) in scores.items():
            risk = predictions[name]
            result = probability_metrics(target, risk, settings["log_loss_clip"]) if len(target) else {}
            if not len(target) or not target.any():
                result["pr_auc_ap"] = None
            uncertainty = intervals.get(name, {})
            row = {"axis": axis, "level": level, "model": name, **counts, **result, **uncertainty,
                   "n_predicted_scheduled": int(supported[ix].sum()),
                   "n_predicted_labelled": int((supported[ix] & scope.target.notna().to_numpy()).sum()),
                   "n_domain_labelled": len(target), "n_domain_shortfall": int(target.sum()),
                   "n_domain_positive_days": int(len(np.unique(days[target.astype(bool)]))),
                   "n_model_fallback": int(fallback[ix].sum())}
            row["brier_skill_score"] = 1 - result["brier_score"] / baseline if baseline else None
            if name == "M2b" and len(target):
                for reference in ("M0", "M3b"):
                    delta = (risk - target) ** 2 - (predictions[reference] - target) ** 2
                    low, high = day_means(days, delta, settings["bootstrap"])
                    row.update({f"brier_delta_vs_{reference}": float(delta.mean()),
                                f"brier_delta_vs_{reference}_ci_low": low,
                                f"brier_delta_vs_{reference}_ci_high": high})
            metrics.append(row)
            if axis in ("all", "station", "event_overlap"):
                calibration.extend({"axis": axis, "level": level, **record}
                                   for record in calibration_rows(name, target, risk, settings["calibration_bin_edges"]))
    return pd.DataFrame(metrics), pd.DataFrame(calibration), pd.DataFrame(audit), predicted
