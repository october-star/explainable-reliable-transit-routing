"""Run the frozen V1 timing-shortfall comparison and export its model and evidence."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from . import figures
from .evaluate import compare_models, day_bootstrap, select_models, test_predictions
from .models import slack_bin, training_support
from .predict import predict_from_artifact
from .prepare_dataset import FEATURES, ROOT, prepare_dataset, sha256, split_dataset


DEFAULT_CONFIG = ROOT / "configs/risk_model_v1.yaml"
DEFAULT_OUTPUT = ROOT / "results/risk_estimation"
SPLIT_COLUMNS = [
    "transfer_id", "service_date", *FEATURES, "label", "target", "arrival_delay_seconds",
    "departure_delay_seconds", "net_transfer_delay_seconds", "realized_slack_seconds",
]


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def split_summary(splits):
    result = []
    for name, data in splits.items():
        result.append({
            "split": name, "start": str(data.service_date.min().date()), "end": str(data.service_date.max().date()),
            "operating_days": data.service_date.nunique(), "scheduled": len(data), "matched": int(data.matched.sum()),
            "labelled": int(data.target.count()), "feasible": int(data.target.eq(0).sum()),
            "insufficient_time": int(data.target.sum()), "cancelled": int(data.label.eq("cancelled").sum()),
            "unknown": int(data.label.eq("unknown").sum()),
        })
    return result


def delay_summary(train, starts):
    stations = {}
    grouped = train.assign(slack_bin=slack_bin(train.planned_slack_seconds.to_numpy(dtype=int), starts))
    for station, group in grouped.groupby("station"):
        delay = group.net_transfer_delay_seconds.astype(float)
        bins = []
        for slot, subset in group.groupby("slack_bin"):
            bins.append({
                "lower_slack_seconds": starts[slot], "upper_slack_seconds": starts[slot + 1] if slot + 1 < len(starts) else None,
                "n": len(subset), "infeasible": int(subset.target.sum()),
                "median_net_delay_seconds": float(subset.net_transfer_delay_seconds.median()),
                "p95_net_delay_seconds": float(subset.net_transfer_delay_seconds.quantile(0.95)),
            })
        stations[station] = {
            "n": len(group), "operating_days": int(group.service_date.nunique()), "infeasible": int(group.target.sum()),
            "mean_net_delay_seconds": float(delay.mean()), "p05_net_delay_seconds": float(delay.quantile(0.05)),
            "median_net_delay_seconds": float(delay.median()), "p95_net_delay_seconds": float(delay.quantile(0.95)),
            "p99_net_delay_seconds": float(delay.quantile(0.99)),
            "arrival_departure_delay_correlation": float(group.arrival_delay_seconds.corr(group.departure_delay_seconds)),
            "slack_bins": bins,
        }
    return stations


def run(output, config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = ROOT / config["dataset"]
    data = prepare_dataset(source, config)
    splits = split_dataset(data, config["splits"])
    train = splits["train"].loc[splits["train"].target.notna()]
    support = training_support(train)
    config_digest = sha256(config_path)

    plots = output / "figures"
    plots.mkdir(parents=True)
    figures.net_delay_distribution(train, plots / "net_delay_distribution.png")
    chosen, retained, tuning = select_models(train, splits["validation"], support, config)
    validation, _, _, _, _ = compare_models(splits["validation"], retained, support, config)
    test = splits["test"]
    comparison, calibration, scores, common, predictions = compare_models(test, retained, support, config)
    intervals = day_bootstrap(test.loc[common, "service_date"].to_numpy(), test.loc[common, "target"].to_numpy(dtype=int),
                              predictions, config["bootstrap"])
    for metrics, val in zip(comparison, validation):
        variant = metrics["model"]
        metrics.update(selected=variant == chosen, parameters=json.dumps(retained[variant]["parameters"], sort_keys=True),
                       validation_brier_score=val["brier_score"], validation_log_loss=val["log_loss"],
                       validation_n_scheduled=val["n_scheduled"], validation_n_labelled=val["n_labelled"],
                       validation_n_evaluated_common=val["n_evaluated_common"],
                       validation_scheduled_prediction_coverage=val["scheduled_prediction_coverage"],
                       validation_labelled_prediction_coverage=val["labelled_prediction_coverage"], **intervals[variant])

    summary = split_summary(splits)
    artifact = {
        "version": config["version"], "target": "timing_shortfall_on_strict_labelled_pair",
        "dataset_sha256": config["dataset_sha256"], "config_sha256": config_digest,
        "training_period": [config["splits"]["train"]["start"], config["splits"]["train"]["end"]],
        "selected_variant": chosen, "parameters": retained[chosen]["parameters"], "support_seconds": support,
        "prediction_features": list(FEATURES), "selected_model": retained[chosen]["model"],
    }
    write_json(output / "model_v1.json", artifact)
    write_json(output / "dataset_summary.json", {
        "version": config["version"], "input": config["dataset"], "dataset_sha256": config["dataset_sha256"],
        "config_sha256": config_digest, "scheduled": len(data), "label_counts": config["label_counts"],
        "labelled": int(data.target.count()), "timing_infeasible": int(data.target.sum()), "splits": summary,
        "training_delay_summary": delay_summary(train, config["slack_bin_starts_seconds"]["standard"]),
        "label_equations_verified": int(data.target.count()), "prediction_features": list(FEATURES),
        "selected_model": chosen, "selection_rule": "validation Brier, then log loss, then frozen candidate order",
        "numeric_log_loss_clip": config["log_loss_clip"], "operating_day_bootstrap": config["bootstrap"],
        "libraries": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib", "PyYAML")},
    })
    pd.DataFrame(summary).to_csv(output / "split_summary.csv", index=False)
    (output / "splits").mkdir()
    for name, frame in splits.items():
        frame.loc[frame.target.notna(), SPLIT_COLUMNS].to_parquet(output / "splits" / f"{name}.parquet", index=False)
    pd.DataFrame(tuning).to_csv(output / "validation_tuning.csv", index=False)
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    calibration = pd.DataFrame(calibration)
    calibration.to_csv(output / "calibration.csv", index=False)
    test_predictions(test, scores, common).to_parquet(output / "test_predictions.parquet", index=False)
    write_json(output / "route_case_predictions.json", {
        "source": "outputs/transfer_tradeoff_examples/20260917/slide_examples.md",
        "source_section": "Example 2 · earliest departure 2026-09-17T08:00:00+02:00",
        "routes": [
            {"route": case["route"], "travel_time_minutes": case["travel_time_minutes"],
             **predict_from_artifact(artifact, case["scheduled_slack_seconds"], case["transfer_station"])}
            for case in config["route_examples"]
        ],
    })
    figures.risk_curves(retained, support, chosen, plots / "risk_curves.png")
    figures.calibration_plot(calibration, config["model_order"], chosen, plots / "calibration_plot.png")
    figures.model_comparison(comparison, plots / "model_comparison.png")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New results directory")
    parser.add_argument("--dataset-v2", type=Path, help="Check frozen M2b and M0 on this Dataset V2 directory")
    args = parser.parse_args()
    if args.dataset_v2:
        from src.generalization.dataset_v2_check import print_check

        print_check(args.dataset_v2, "risk")
        return
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".risk-run-", dir=args.output.parent) as temp:
        staging = Path(temp) / "results"
        selected = run(staging, args.config)
        staging.rename(args.output)
    print(f"Selected on validation: {selected}")
    print(args.output)


if __name__ == "__main__":
    main()
