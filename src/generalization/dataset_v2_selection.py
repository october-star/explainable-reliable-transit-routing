"""Freeze the second-round Dataset V2 OD selection from the GTFS-only screen."""

import json

import pandas as pd

from src.risk.prepare_dataset import ROOT, sha256

from .od_schedule import od_name
from .od_screening import choose_ods, overlap_table


def select_ods(plan):
    source = ROOT / plan["screening_results"]
    config_path = ROOT / plan["screening_config"]
    screening = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if sha256(config_path) != manifest["config_sha256"]:
        raise ValueError("Dataset V2 requires the frozen GTFS-only screening outputs")
    fixed = [dict(item, od_id=od_name((item["origin"], item["destination"]))) for item in plan["fixed_ods"]]
    fixed_ids = [item["od_id"] for item in fixed]
    candidates = [od_name(pair) for pair in screening["candidate_ods"] if od_name(pair) not in fixed_ids]
    event_file = source / "unique_transfers.parquet"
    request_file = source / "request_opportunities.parquet"
    events = dict(tuple(pd.read_parquet(event_file).groupby("od")))
    requests = dict(tuple(pd.read_parquet(request_file).groupby("od")))
    selected, ranking = choose_ods(fixed_ids, candidates, events, requests, screening["selection"], roles=("decision",))
    if selected:
        result = selected[0]
        origin, destination = next(pair for pair in screening["candidate_ods"] if od_name(pair) == result["od"])
        fixed.append({"origin": origin, "destination": destination, "od_id": result["od"],
                      "role": "decision_generalization"})
    ids = [item["od_id"] for item in fixed]
    overlap = overlap_table(ids, events)
    return {
        "source": plan["screening_results"], "screening_config_sha256": manifest["config_sha256"],
        "frozen_screening_outputs": {path.name: sha256(path) for path in (event_file, request_file)},
        "screening_dates": manifest["days"], "ods": fixed,
        "decision_candidates": json.loads(ranking.drop(columns="round").to_json(orient="records", double_precision=15)),
        "screening_overlap": json.loads(overlap.to_json(orient="records", double_precision=15)),
        "decision_status": "selected" if selected else "no_candidate_passed",
    }
