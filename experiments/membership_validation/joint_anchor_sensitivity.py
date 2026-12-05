"""Compare joint time–risk representation collisions in a 2×2 experiment."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.risk.prepare_dataset import ROOT
from src.scoring.fuzzy.inference import partition
from .risk_anchor_sensitivity import ALTERNATIVES as RISK_ALTERNATIVES
from .time_anchor_sensitivity import ALTERNATIVES as TIME_ALTERNATIVES, TIME, markdown_table, populations
from .validate_membership import load_frozen_pool


def joint_metrics(points, vectors, request_count):
    keys = pd.DataFrame(np.round(vectors, 12), index=points.index)
    keys["request_id"] = points.request_id
    duplicated = keys.duplicated(keep=False)
    affected = keys.loc[duplicated, "request_id"].nunique()
    return affected, affected / request_count, int(duplicated.sum()), duplicated.mean()


def run(config, output):
    model, pool = load_frozen_pool(config)
    groups = populations(pool)
    points = groups["Pareto-optimal distinct points"]
    request_count = groups["Risk-valid records"].request_id.nunique()
    if not len(points) or not request_count:
        raise ValueError("No risk-valid Pareto points")
    time_options = {"V1": model.additional_time_minutes, "T3": TIME_ALTERNATIVES["T3"]}
    risk_options = {"V1": model.risk_percent, "R1": RISK_ALTERNATIVES["R1"]}
    time_vectors = {name: partition(points[TIME], knots) for name, knots in time_options.items()}
    risk_vectors = {name: partition(100 * points.predicted_risk, knots) for name, knots in risk_options.items()}
    rows = []
    for time, risk in product(time_options, risk_options):
        vectors = np.column_stack((time_vectors[time], risk_vectors[risk]))
        affected, rate, collided, point_rate = joint_metrics(points, vectors, request_count)
        rows.append((time, risk, affected, rate, collided, point_rate))
    table = pd.DataFrame(rows, columns=["time_config", "risk_config", "affected_requests",
                                       "affected_rate", "colliding_points", "colliding_point_rate"])
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / "joint_anchor_comparison.csv", index=False)
    report = [
        "# A4.7｜联合锚点敏感性", "",
        f"固定候选、M2b 预测和 Fuzzy V1 规则。统计 {request_count:,} 个风险有效请求和 "
        f"{len(points):,} 个请求内去重后的 Pareto 时间–风险点。", "",
        "时间 V1 为 0 / 5 / 15 分钟，T3 为 0 / 10 / 45 分钟；"
        "风险 V1 为 0.5 / 2 / 5%，R1 为 0.1 / 2 / 5%。", "",
        "同一请求中，不同的时间–风险点如果具有相同的六维联合隶属向量（保留 12 位小数比较），"
        "则属于联合碰撞。请求比例以全部风险有效请求为分母；点占比以前沿去重点为分母。", "",
        markdown_table(table, ["时间", "风险", "碰撞请求数", "请求占比", "碰撞点数", "点占比"],
                       [str, str, lambda n: f"{n:,}", lambda x: f"{x:.2%}",
                        lambda n: f"{n:,}", lambda x: f"{x:.2%}"]), "",
        "联合碰撞小于原方案，不代表推荐更好。此实验不计算 Top-1，也未选定新默认锚点。"
        "若据此调整锚点，独立日期仍需验证。", "",
    ]
    (output / "joint_anchor_sensitivity.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/joint_anchor_sensitivity")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
