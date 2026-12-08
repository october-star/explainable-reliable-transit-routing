"""Select models on validation days and evaluate their probabilities on common rows."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .models import fit_variant, score_queries
from .prepare_dataset import FEATURES


def probability_metrics(target, risk, clip):
    stable = np.clip(risk, clip, 1 - clip)
    return {
        "brier_score": float(np.mean((risk - target) ** 2)),
        "log_loss": float(-np.mean(target * np.log(stable) + (1 - target) * np.log1p(-stable))),
        "pr_auc_ap": float(average_precision_score(target, risk)) if target.any() else None,
        "mean_predicted_risk": float(risk.mean()),
        "observed_risk": float(target.mean()),
    }


def parameter_grid(model, config):
    if model == "M1":
        return [
            {"binning": name, "bin_starts_seconds": starts, "prior_strength": strength}
            for name, starts in config["slack_bin_starts_seconds"].items()
            for strength in config["smoothing_strength"]
        ]
    if model in ("M2a", "M2b"):
        return [{"C": c} for c in config["logistic_c"]]
    return [{}]


def select_models(train, validation, support, config):
    retained, tuning = {}, []
    clip = config["log_loss_clip"]
    queries = validation.loc[:, list(FEATURES)]
    labelled = validation.target.notna().to_numpy()
    shared = score_queries({"kind": "constant", "risk": 0.0}, support, queries)[1] & labelled
    target = validation.loc[shared, "target"].to_numpy(dtype=int)
    for variant in config["model_order"]:
        trials = []
        for parameters in parameter_grid(variant, config):
            model = fit_variant(variant, train, parameters)
            risk, supported, _ = score_queries(model, support, queries)
            if not np.array_equal(shared, supported & labelled):
                raise ValueError("Validation variants must use identical labelled rows")
            metrics = probability_metrics(target, risk[shared], clip)
            trials.append({"variant": variant, "parameters": parameters, "model": model, **metrics})
        best = min(trials, key=lambda trial: (trial["brier_score"], trial["log_loss"]))
        retained[variant] = best
        for trial in trials:
            tuning.append({
                "model": variant, "parameters": json.dumps(trial["parameters"], sort_keys=True),
                "selected_within_variant": trial is best, "n_evaluated": len(target),
                **{name: trial[name] for name in ("brier_score", "log_loss", "pr_auc_ap")},
            })
    chosen = min(retained, key=lambda variant: (retained[variant]["brier_score"], retained[variant]["log_loss"]))
    return chosen, retained, tuning


def calibration_rows(variant, target, risk, edges):
    bins = np.minimum(np.searchsorted(edges, risk, side="right") - 1, len(edges) - 2)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        include = bins == i
        n = int(include.sum())
        failures = int(target[include].sum())
        rows.append({
            "model": variant, "bin": i + 1, "bin_lower": lo, "bin_upper": hi, "n": n,
            "infeasible": failures, "mean_predicted_risk": float(risk[include].mean()) if n else None,
            "observed_risk": failures / n if n else None,
        })
    return rows


def day_bootstrap(days, target, predictions, config):
    _, groups = np.unique(days, return_inverse=True)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(config["seed"])
    draws = rng.integers(len(sizes), size=(config["draws"], len(sizes)))
    denominators = sizes[draws].sum(axis=1)
    means = {
        model: np.bincount(groups, weights=(risk - target) ** 2)[draws].sum(axis=1) / denominators
        for model, risk in predictions.items()
    }
    result = {}
    for model, values in means.items():
        brier = np.quantile(values, [0.025, 0.975])
        skill = np.quantile(1 - values / means["M0"], [0.025, 0.975])
        result[model] = dict(brier_ci_low=float(brier[0]), brier_ci_high=float(brier[1]),
                             bss_ci_low=float(skill[0]), bss_ci_high=float(skill[1]))
    return result


def compare_models(rows, retained, support, config):
    queries = rows.loc[:, list(FEATURES)]
    labelled = rows.target.notna().to_numpy()
    scores = {name: score_queries(item["model"], support, queries) for name, item in retained.items()}
    common = np.logical_and.reduce([supported for _, supported, _ in scores.values()]) & labelled
    target = rows.loc[common, "target"].to_numpy(dtype=int)
    predictions = {name: risk[common] for name, (risk, _, _) in scores.items()}
    metrics = {name: probability_metrics(target, risk, config["log_loss_clip"])
               for name, risk in predictions.items()}
    baseline = metrics["M0"]["brier_score"]
    results, calibration = [], []
    for name, (risk, supported, fallback) in scores.items():
        results.append({
            "model": name, **metrics[name], "brier_skill_score": 1 - metrics[name]["brier_score"] / baseline,
            "n_scheduled": len(rows), "n_predicted_scheduled": int(supported.sum()),
            "scheduled_prediction_coverage": float(supported.mean()),
            "n_labelled": int(labelled.sum()), "n_predicted_labelled": int((supported & labelled).sum()),
            "labelled_prediction_coverage": float(supported[labelled].mean()),
            "n_evaluated_common": len(target), "n_infeasible_evaluated": int(target.sum()),
            "n_fallback": int(fallback.sum()),
        })
        calibration.extend(calibration_rows(name, target, predictions[name], config["calibration_bin_edges"]))
    return results, calibration, scores, common, predictions


def test_predictions(rows, scores, common):
    table = rows[["transfer_id", "service_date", *FEATURES, "label", "target", "realized_slack_seconds"]].copy()
    table["used_for_evaluation"] = common
    for name, (risk, supported, fallback) in scores.items():
        table[f"{name}_risk"] = risk
        table[f"{name}_prediction_supported"] = supported
        table[f"{name}_fallback_used"] = fallback
    return table
