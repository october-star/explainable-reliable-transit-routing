"""Read Dataset V2 through the frozen risk, Numeric and Fuzzy implementations."""

import json

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import brier_score_loss

from src.risk.prepare_dataset import ROOT, sha256, validate_timing_labels
from src.scoring.evaluate import attach_history

from .dataset_v2_metrics import PREDICTION, predict_events


def load_tables(directory, names, manifest):
    tables = {}
    for name in names:
        path = directory / name
        if sha256(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Dataset V2 hash mismatch: {name}")
        tables[name] = pd.read_parquet(path)
    return tables


def frozen_model(path, digest):
    file = ROOT / path
    if sha256(file) != digest:
        raise ValueError("The frozen risk artifact hash changed")
    return json.loads(file.read_text(encoding="utf-8"))


def risk_check(planned, history, model, probability):
    predictions = predict_events(planned, model)
    pd.testing.assert_frame_equal(predictions[PREDICTION], planned[PREDICTION])
    strict = validate_timing_labels(history)
    joined = planned.merge(strict[["transfer_id", "target"]], on="transfer_id", validate="one_to_one")
    if len(joined) != len(planned) or len(joined) != len(strict):
        raise ValueError("Basic risk validation requires corresponding unique planned and historical events")
    metrics = []
    for split in ("all", "reference_test", "external_test"):
        scope = joined if split == "all" else joined.loc[joined.split.eq(split)]
        scored = scope.loc[scope.prediction_supported & scope.target.notna()]
        result = {"split": split, "n_common_events": len(scored), "n_insufficient_time": int(scored.target.sum())}
        if scored.empty:
            result.update({"M0": None, "M2b": None})
        else:
            target = scored.target.to_numpy(dtype=int)
            result["M0"] = float(brier_score_loss(target, np.full(len(target), probability)))
            result["M2b"] = float(brier_score_loss(target, scored.predicted_risk))
        metrics.append(result)
    return {"model": "M2b", "checked_predictions": len(planned), "shared_support_m0_probability": probability,
            "brier_score": metrics}


def routing_check(directory, manifest, evaluator):
    requests = load_tables(directory, ["requests.parquet"], manifest)["requests.parquet"]
    by_cell = ["od_id", "service_date", "coverage_status"]
    sample = requests.groupby(by_cell, sort=False).head(1).copy()
    candidate_file = directory / "candidate_routes.parquet"
    if sha256(candidate_file) != manifest["files"][candidate_file.name]["sha256"]:
        raise ValueError("Dataset V2 candidate hash mismatch")
    candidates = pd.read_parquet(candidate_file, filters=[("request_id", "in", sample.request_id.tolist())])
    if set(candidates.columns) != set(manifest["candidate_columns"]):
        raise ValueError("The candidate table has columns outside the frozen schedule-only schema")
    position = pd.Series(np.arange(len(sample)), index=sample.request_id)
    candidates = candidates.sort_values("request_id", key=lambda keys: keys.map(position), kind="stable")

    configs = manifest["frozen_config_sha256"]
    if evaluator == "numeric":
        from src.scoring.evaluate import choose_all

        config = read_frozen_config("configs/numeric_model_v1.yaml", configs)
        profiles = config["preference_profiles"]
        _, picks, coverage, _, _ = choose_all(
            sample, candidates, profiles, np.array([profiles["balanced"]]), config["cost_tie_tolerance_minutes"],
        )
        np.testing.assert_array_equal(coverage.coverage_status, sample.coverage_status)
    elif evaluator == "fuzzy":
        from src.scoring.fuzzy.inference import Sugeno
        from src.scoring.fuzzy.ranking import CandidatePool
        from src.scoring.fuzzy.run_experiment import score_profiles

        config = read_frozen_config("configs/fuzzy_model_v1.yaml", configs)
        pool = CandidatePool(candidates, sample, config["score_tolerance"])
        np.testing.assert_array_equal(pool.coverage, sample.coverage_status)
        _, _, picks, _, _ = score_profiles(pool, Sugeno.from_config(config), config["preference_profiles"])
    else:
        raise ValueError(f"Unknown routing validator: {evaluator}")

    # The legacy disruption name is translated only on the label side of the post-ranking join.
    history = load_tables(directory, ["historical_transfers.parquet"], manifest)["historical_transfers.parquet"]
    relevant = history.loc[history.transfer_id.isin(candidates.transfer_id)].copy()
    relevant["label"] = relevant.label.replace({"skipped_stop": "not_stopping"})
    observed, linkage = attach_history(candidates.drop_duplicates("route_id"), picks, relevant)
    if observed.loc[observed.route_id.notna(), "observed_label"].eq("no_route").any():
        raise ValueError("A recommended route missed its post-ranking history join")
    return {"model": evaluator, "n_dataset_requests": len(requests), "n_checked_requests": len(sample),
            "n_checked_candidates": len(candidates), "n_policy_rows": len(picks),
            "n_recommendations_linked": int(observed.route_id.notna().sum()), "linkage": linkage,
            "sampling": "first request per OD, operating date and coverage status"}


def read_frozen_config(path, hashes):
    file = ROOT / path
    if sha256(file) != hashes[path]:
        raise ValueError(f"The frozen configuration changed: {path}")
    return yaml.safe_load(file.read_text(encoding="utf-8"))


def run_check(directory, evaluator):
    manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != "dataset-v2":
        raise ValueError("Expected a Dataset V2 manifest")
    if evaluator == "risk":
        tables = load_tables(directory, ["planned_transfers.parquet", "historical_transfers.parquet"], manifest)
        m2b = manifest["models"]["M2b"]
        model = frozen_model(m2b["path"], m2b["sha256"])
        return risk_check(tables["planned_transfers.parquet"], tables["historical_transfers.parquet"],
                          model, manifest["models"]["M0"]["probability"])
    return routing_check(directory, manifest, evaluator)


def print_check(directory, evaluator):
    print(json.dumps(run_check(directory, evaluator), ensure_ascii=False, indent=2, allow_nan=False))
