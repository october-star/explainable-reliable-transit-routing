"""Shared pre-trip timing-risk interface for downstream route scoring."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from .models import score_queries
from .prepare_dataset import ROOT


DEFAULT_MODEL = ROOT / "results/risk_estimation/model_v1.json"


def predict_transfer_risk(scheduled_slack_seconds, transfer_station, *, artifact_path=DEFAULT_MODEL):
    artifact = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    return predict_from_artifact(artifact, scheduled_slack_seconds, transfer_station)


def predict_from_artifact(artifact, scheduled_slack_seconds, transfer_station):
    slack = float(scheduled_slack_seconds)
    if not math.isfinite(slack):
        raise ValueError("Scheduled slack must be finite")
    queries = pd.DataFrame({"planned_slack_seconds": [slack], "station": [transfer_station]})
    risk, supported, fallback = score_queries(artifact["selected_model"], artifact["support_seconds"], queries)
    probability = float(risk[0]) if supported[0] else None
    return {
        "model": artifact["selected_variant"],
        "model_version": artifact["version"],
        "transfer_station": transfer_station,
        "scheduled_slack_seconds": int(slack) if slack.is_integer() else slack,
        "predicted_risk": probability,
        "predicted_reliability": 1.0 - probability if probability is not None else None,
        "prediction_supported": bool(supported[0]),
        "fallback_used": bool(fallback[0]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduled-slack-seconds", type=int, required=True)
    parser.add_argument("--transfer-station", required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(json.dumps(predict_transfer_risk(args.scheduled_slack_seconds, args.transfer_station,
                                          artifact_path=args.model), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
