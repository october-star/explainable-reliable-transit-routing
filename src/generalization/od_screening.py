"""Screen OD pairs on planned transfer novelty and credible time–risk choices."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.evaluation.build_historical_transfer_sample import GTFS
from src.evaluation.screen_routing_ods import clock, seconds
from src.risk.models import score_queries
from src.risk.prepare_dataset import ROOT, sha256
from src.scoring.fuzzy.inference import Sugeno

from .od_schedule import DEFAULT_CACHE, DEFAULT_SCREEN, od_name, prepare_schedule
from .od_screening_report import write_outputs
from .replay import DEFAULT_PLAN, read_plan

DEFAULT_OUTPUT = ROOT / "results/od_screening/20261116_20261122"
NUMERIC = ROOT / "configs/numeric_model_v1.yaml"
FUZZY = ROOT / "configs/fuzzy_model_v1.yaml"
LEG_FIELDS = {
    side: ["service_date", f"{side}_trip_id", f"{side}_stop_sequence"] for side in ("incoming", "outgoing")
}
PATTERN = ["station", "incoming_train_number", "outgoing_train_number", "transfer_arrival", "transfer_departure"]


def pair_members(arrivals, risks, minimum_time, minimum_gap):
    """Return the members of meaningful trade-offs on a time/risk Pareto frontier."""
    earlier = arrivals[:, None] <= arrivals
    lower = risks[:, None] <= risks
    strictly_better = (arrivals[:, None] < arrivals) | (risks[:, None] < risks)
    frontier = np.flatnonzero(~(earlier & lower & strictly_better).any(axis=0))
    times, probabilities = arrivals[frontier], risks[frontier]
    pairs = ((times - times[:, None] >= minimum_time)
             & (probabilities[:, None] - probabilities >= minimum_gap - 1e-12))
    return frontier[pairs.any(axis=0) | pairs.any(axis=1)]


def audit_requests(routes, days, grid, minimum_time, minimum_gap):
    start, end = (seconds(grid[name]) for name in ("start", "end_inclusive"))
    window = grid["departure_window_seconds"]
    daily = {date: group for date, group in routes.groupby("service_date")}
    requests, diversity = [], []
    for day in days:
        scheduled = daily.get(day, routes.iloc[:0]).sort_values("departure_seconds", kind="stable")
        one_transfer = scheduled.station.notna()
        supported = scheduled.prediction_supported.to_numpy(dtype=bool)
        departures = scheduled.departure_seconds.to_numpy()
        arrivals = scheduled.arrival_seconds.to_numpy()
        risks = scheduled.predicted_risk.to_numpy(dtype=float)
        transfer_ids = scheduled.transfer_id.to_numpy()
        starts = np.arange(start, end + 1, grid["step_seconds"])
        left = departures.searchsorted(starts)
        right = departures.searchsorted(starts + window)
        for earliest, lo, hi in zip(starts, left, right):
            pool = np.arange(lo, hi)
            direct = pool[~one_transfer.iloc[pool].to_numpy()]
            eligible = pool[one_transfer.iloc[pool].to_numpy()]
            usable = eligible[supported[eligible]]
            fastest_direct = arrivals[direct].min() if len(direct) else np.inf
            competitive = usable[arrivals[usable] < fastest_direct]
            all_members = pair_members(arrivals[usable], risks[usable], minimum_time, minimum_gap)
            members = pair_members(arrivals[competitive], risks[competitive], minimum_time, minimum_gap)
            ids = sorted(set(transfer_ids[competitive[members]]))
            requests.append({"service_date": day, "request_time": clock(int(earliest)),
                             "n_direct": len(direct), "n_eligible_transfers": len(eligible),
                             "n_supported_transfers": len(usable), "transfer_only_tradeoff": bool(len(all_members)),
                             "competitive_tradeoff": bool(ids), "tradeoff_transfer_ids": ids})
            if ids:
                baseline_arrival = arrivals[eligible].min()
                for index in competitive[members]:
                    diversity.append((transfer_ids[index], (arrivals[index] - baseline_arrival) / 60, risks[index]))
    return pd.DataFrame(requests), pd.DataFrame(
        diversity, columns=["transfer_id", "additional_minutes", "predicted_risk"],
    ).drop_duplicates()


def distribution(exposures, model):
    """Count distinct transfer/band memberships in decision-relevant pairs."""
    models = {
        "additional_minutes": ([0, 1e-12, 5, 15, np.inf], ["0", ">0–<5", "5–<15", "15+"]),
        "predicted_risk": ([0, 0.005, 0.02, 0.05, np.inf], ["0–<0.5%", "0.5–<2%", "2–<5%", "5%+"]),
    }
    rows = []
    for field, (edges, names) in models.items():
        bands = pd.cut(exposures[field], edges, labels=names, right=False)
        counts = exposures.assign(band=bands).groupby("band", observed=False).transfer_id.nunique()
        rows.extend({"dimension": field, "band": label, "n_events": int(count)} for label, count in counts.items())
    time, risk = model.memberships(exposures.additional_minutes, exposures.predicted_risk)
    for field, weights in (("additional_minutes", time), ("predicted_risk", risk)):
        overlap = (weights > 0).sum(axis=1) > 1
        rows.append({"dimension": field, "band": "overlapping_memberships",
                     "n_events": int(exposures.loc[overlap, "transfer_id"].nunique())})
    return pd.DataFrame(rows)


def unique_events(routes, thresholds):
    events = routes.loc[routes.transfer_id.notna()].drop_duplicates(["od", "transfer_id"]).copy()
    events["tight_supported"] = (
        events.prediction_supported
        & events.planned_slack_seconds.le(events.station.map(thresholds))
    )
    return events


def features(events, requests, known, gate):
    marginal_mask = ~events.transfer_id.isin(known.transfer_id)
    new = events.loc[marginal_mask]
    supported = new.loc[new.prediction_supported]
    tight = supported.loc[supported.tight_supported]
    known_legs = {side: pd.MultiIndex.from_frame(known[columns]) for side, columns in LEG_FIELDS.items()}
    both_new = np.ones(len(supported), dtype=bool)
    for side, columns in LEG_FIELDS.items():
        both_new &= ~pd.MultiIndex.from_frame(supported[columns]).isin(known_legs[side])

    supported_ids = set(supported.transfer_id)
    novel_tradeoff = requests.tradeoff_transfer_ids.map(lambda ids: not supported_ids.isdisjoint(ids))
    n_requests = len(requests)
    n_events = len(events)
    n_novel = len(new)
    support_rate = events.prediction_supported.mean() if n_events else 0.0
    novelty_rate = n_novel / n_events if n_events else 0.0
    tradeoff_rate = requests.competitive_tradeoff.mean()
    risk_failures = []
    if novelty_rate < gate["minimum_unique_transfer_ratio"]:
        risk_failures.append("unique_ratio")
    if n_novel < gate["minimum_unique_events"]:
        risk_failures.append("unique_count")
    if support_rate < gate["minimum_prediction_coverage"]:
        risk_failures.append("prediction_coverage")
    decision_failures = risk_failures.copy()
    if tradeoff_rate < gate["minimum_tradeoff_request_rate"]:
        decision_failures.append("competitive_tradeoff")
    return {
        "n_events": n_events, "n_unique_events": n_novel, "unique_ratio": novelty_rate,
        "n_supported_events": int(events.prediction_supported.sum()), "prediction_coverage": support_rate,
        "n_unique_supported_events": len(supported),
        "n_unique_supported_both_legs_new": int(both_new.sum()),
        "n_unique_supported_tight_events": len(tight), "n_days_with_unique_tight_events": int(tight.service_date.nunique()),
        "n_unique_supported_bern": int(supported.station.eq("Bern").sum()),
        "n_unique_supported_olten": int(supported.station.eq("Olten").sum()),
        "n_unique_tight_bern": int(tight.station.eq("Bern").sum()),
        "n_unique_tight_olten": int(tight.station.eq("Olten").sum()),
        "n_unique_timetable_patterns": len(supported.drop_duplicates(PATTERN)),
        "n_requests": n_requests, "requests_with_direct_rate": requests.n_direct.gt(0).mean(),
        "requests_with_supported_transfer_rate": requests.n_supported_transfers.gt(0).mean(),
        "requests_fully_supported_transfer_rate": (
            requests.n_eligible_transfers.gt(0) & requests.n_supported_transfers.eq(requests.n_eligible_transfers)
        ).mean(),
        "transfer_only_tradeoff_rate": requests.transfer_only_tradeoff.mean(),
        "competitive_tradeoff_rate": tradeoff_rate, "marginal_tradeoff_rate": novel_tradeoff.mean(),
        "weekend_competitive_tradeoff_rate": requests.loc[
            pd.to_datetime(requests.service_date, format="%Y%m%d").dt.dayofweek.ge(5), "competitive_tradeoff"
        ].mean(),
        "risk_gates_failed": ",".join(risk_failures), "decision_gates_failed": ",".join(decision_failures),
    }


def choose_ods(baselines, candidates, events, requests, gate, *, roles=("risk", "decision")):
    known = pd.concat([events[od] for od in baselines], ignore_index=True).drop_duplicates("transfer_id")
    selections, rounds = [], []
    for role in roles:
        remaining = [od for od in candidates if od not in {choice["od"] for choice in selections}]
        stats = pd.DataFrame([{"od": od, **features(events[od], requests[od], known, gate)} for od in remaining])
        primary = (["n_unique_supported_tight_events", "n_unique_supported_events", "n_unique_supported_both_legs_new"]
                   if role == "risk" else
                   ["marginal_tradeoff_rate", "n_unique_timetable_patterns", "n_unique_supported_events"])
        ranked = stats.sort_values([*primary, "od"], ascending=[False, False, False, True])
        rounds.append(ranked.assign(round=role))
        eligible = ranked.loc[ranked[f"{role}_gates_failed"].eq("")]
        if not eligible.empty:
            chosen = eligible.iloc[0]
            selections.append({"role": role, **chosen.to_dict()})
            known = pd.concat([known, events[chosen.od]], ignore_index=True).drop_duplicates("transfer_id")
    return selections, pd.concat(rounds, ignore_index=True)


def overlap_table(ods, events):
    pairs = {od: set(events[od].transfer_id) for od in ods}
    return pd.DataFrame([
        {"od": left, "comparison_od": right, "n_shared": len(pairs[left] & pairs[right]),
         "jaccard": len(pairs[left] & pairs[right]) / len(pairs[left] | pairs[right]) if pairs[left] | pairs[right] else 0}
        for left in ods for right in ods
    ])


def run(config, output, gtfs_root, cache, workers):
    plan, routes, feeds = prepare_schedule(config, gtfs_root, cache, workers)
    numeric = yaml.safe_load(NUMERIC.read_text(encoding="utf-8"))
    frozen = read_plan(DEFAULT_PLAN)
    artifact_path = ROOT / numeric["risk_artifact"]
    if sha256(artifact_path) != numeric["risk_artifact_sha256"]:
        raise ValueError("Frozen M2b artifact hash mismatch")
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if artifact["selected_variant"] != numeric["risk_variant"]:
        raise ValueError("Expected the frozen M2b model")
    fuzzy = Sugeno.from_config(yaml.safe_load(FUZZY.read_text(encoding="utf-8")))
    routes["od"] = routes.origin + " → " + routes.destination
    # Direct itineraries are retained as a structural comparison without a risk prediction.
    routes = routes.loc[routes.station.isna() | routes.station.isin(artifact["support_seconds"])].copy()
    risk, supported, _ = score_queries(artifact["selected_model"], artifact["support_seconds"], routes)
    routes = routes.assign(predicted_risk=risk, prediction_supported=supported)
    dates = pd.date_range(plan["start"], plan["end"]).strftime("%Y%m%d")
    baselines, candidates = ([od_name(pair) for pair in plan[name]] for name in ("baseline_ods", "candidate_ods"))
    od_events = unique_events(routes, plan["tight_slack_upper_seconds"])
    events, requests, distributions = {}, {}, []
    for od in baselines + candidates:
        print(f"Auditing {od}", flush=True)
        events[od] = od_events.loc[od_events.od.eq(od)]
        requests[od], exposures = audit_requests(
            routes.loc[routes.od.eq(od)], dates, numeric["request_grid"],
            plan["minimum_extra_time_seconds"], plan["minimum_predicted_risk_gap_pp"] / 100,
        )
        distributions.append(distribution(exposures, fuzzy).assign(od=od))

    selections, rounds = choose_ods(baselines, candidates, events, requests, plan["selection"])
    analysis_sources = [Path(__file__), Path(__file__).with_name("od_screening_report.py")]
    manifest = {"experiment_id": plan["experiment_id"], "config_sha256": sha256(config), "days": list(dates),
                "feeds": feeds, "frozen_files": frozen["frozen_files"], "risk_artifact_sha256": sha256(artifact_path),
                "analysis_code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in analysis_sources}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / output.name
        stage.mkdir()
        stage_requests = pd.concat([table.assign(od=od) for od, table in requests.items()], ignore_index=True)
        write_outputs(stage, plan, manifest, stage_requests, routes, od_events, rounds, selections,
                      overlap_table(baselines + candidates, events), pd.concat(distributions, ignore_index=True))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SCREEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gtfs-root", type=Path, default=GTFS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.config, args.output, args.gtfs_root, args.cache, args.workers)


if __name__ == "__main__":
    main()
