"""Compare time-anchor saturation on the frozen Fuzzy V1 candidate pool."""

import argparse
from pathlib import Path

import pandas as pd

from src.risk.prepare_dataset import ROOT
from src.scoring.fuzzy.inference import partition
from .validate_membership import load_frozen_pool


TIME = "additional_time_minutes"
POINT = ["request_id", TIME, "predicted_risk"]
ALTERNATIVES = {"T1": (0, 5, 30), "T2": (0, 10, 30), "T3": (0, 10, 45), "T4": (0, 15, 60)}


def populations(pool):
    supported = pool.table.loc[pool.supported]
    pareto = supported.loc[~pool.pareto[pool.positions].to_numpy(dtype=bool)]
    return {
        "All eligible records": pool.table.loc[pool.table[TIME].notna()],
        "Risk-valid records": supported,
        "Distinct time–risk points": supported.drop_duplicates(POINT),
        "Pareto-optimal records": pareto,
        "Pareto-optimal distinct points": pareto.drop_duplicates(POINT),
    }


def request_saturation(points, request_ids, upper):
    saturated = points.loc[points[TIME].ge(upper)]
    grouped = saturated.groupby("request_id")[TIME].agg(["size", "min", "max", "nunique"])
    counts = grouped["size"].reindex(request_ids, fill_value=0)
    affected = grouped.loc[grouped["nunique"].ge(2)]
    spreads = affected["max"] - affected["min"]
    return {
        "eligible_requests": len(request_ids),
        "affected_requests": len(affected),
        "affected_rate": len(affected) / len(request_ids),
        "mean_saturated_points_per_request": counts.mean(),
        "mean_spread_affected_minutes": spreads.mean(),
        "max_spread_affected_minutes": spreads.max(),
    }


def markdown_table(frame, fields, formats):
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join(["---"] * len(fields)) + " |"
    rows = ["| " + " | ".join(formatter(value) for formatter, value in zip(formats, row)) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def run(config, output):
    model, pool = load_frozen_pool(config)
    groups = populations(pool)
    eligible = groups["All eligible records"]
    points = groups["Pareto-optimal distinct points"]
    request_ids = groups["Risk-valid records"].request_id.unique()
    if not len(request_ids):
        raise ValueError("No requests with valid risk predictions")
    baseline = model.additional_time_minutes
    configurations = {"V1": baseline, **ALTERNATIVES}
    population_rows = []
    for name, frame in groups.items():
        population_rows.append({"population": name, "count": len(frame),
                                "saturation": frame[TIME].ge(baseline[-1]).mean()})
    anchor_rows, request_rows = [], []
    for name, knots in configurations.items():
        degrees = partition(eligible[TIME], knots).mean(axis=0)
        anchor_rows.append({
            "configuration": name, "anchors": " / ".join(f"{value:g}" for value in knots),
            "all_saturation": eligible[TIME].ge(knots[-1]).mean(),
            "pareto_saturation": points[TIME].ge(knots[-1]).mean(),
            **dict(zip(("mean_short", "mean_moderate", "mean_long"), degrees)),
        })
        request_rows.append({"configuration": name, **request_saturation(points, request_ids, knots[-1])})
    population_summary, anchors, requests = map(pd.DataFrame, (population_rows, anchor_rows, request_rows))
    decimal = lambda value: "—" if pd.isna(value) else f"{value:.3f}"
    percent = lambda value: f"{value:.2%}"
    integer = lambda value: f"{value:,}"
    report = [
        "# A4 — 时间锚点饱和敏感性", "",
        "冻结候选、M2b 风险和 Fuzzy V1 规则；仅在分析中替换时间锚点，不改配置、不重新训练、不比较推荐优劣。", "",
        "## A4.1 — 锚点对比", "",
        "上饱和指额外时间 ≥ Long 锚点。平均隶属度基于全部合格候选；Pareto 饱和率基于去重后的前沿点。", "",
        markdown_table(anchors, ["配置", "锚点（分钟）", "全部饱和率", "Pareto 饱和率", "平均 Short",
                                 "平均 Moderate", "平均 Long"],
                       [str, str, percent, percent, decimal, decimal, decimal]), "",
        "T1 对 V1 只改上锚点；T2 对 T1 只改中锚点。T3、T4 用于比较更宽的过渡区，不代表乘客语义已获验证。", "",
        "## A4.2 — 请求内区分损失", "",
        "受影响请求：同一请求内至少两个额外时间不同的 Pareto 点都落在上饱和区。"
        "在这些时间锚点下，额外时间非负，左肩只含 0，故不同时间的完全相同向量只会在上肩出现。"
        "分母为至少有一个风险有效候选的请求；平均饱和点数包含零个饱和点的请求。"
        "时间跨度为每个受影响请求内饱和点的最大时间减最小时间；均值和最大值仅在受影响请求中统计。", "",
        markdown_table(requests, ["配置", "合格请求", "受影响请求", "受影响比例", "平均饱和点数",
                                  "平均跨度（分钟）", "最大跨度（分钟）"],
                       [str, integer, integer, percent, decimal, decimal, decimal]), "",
        "## A4.3 — V1 统一统计口径", "",
        markdown_table(population_summary, ["统计对象", "数量", "上饱和率"], [str, integer, percent]), "",
        "额外时间始终以同一请求中全部合格候选的最快路线为基准。"
        "Pareto 仅比较风险有效的记录，且仅在同一请求内判断支配；"
        "相同时间与风险不会互相支配。去重同样只在请求内进行。"
        "评估筛选效应时比较同为记录、或同为去重点的两组；不要把筛选和去重混在一起。", "",
        "饱和减少只说明时间隶属函数区分了更多输入，不代表最终推荐更好。"
        "下一步再比较 Top-1 是否改变以及时间与风险的取舍；任何据此选出的新锚点需用独立日期验证。", "",
    ]
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("time_anchor_comparison", anchors), ("time_anchor_requests", requests),
                        ("time_anchor_populations", population_summary)):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "time_anchor_sensitivity.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/time_anchor_sensitivity")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
