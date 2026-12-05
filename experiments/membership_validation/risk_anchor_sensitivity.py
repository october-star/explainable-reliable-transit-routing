"""Diagnose frozen M2b granularity and compare risk-anchor collisions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.risk.prepare_dataset import ROOT
from src.scoring.fuzzy.inference import partition
from .time_anchor_sensitivity import TIME, markdown_table, populations
from .validate_membership import load_frozen_pool


ALTERNATIVES = {"R1": (.1, 2, 5), "R2": (.05, 2, 5), "R3": (.1, 1, 5), "R4": (.1, 2, 6)}


def collision_summary(points, vectors, value_column, request_count):
    keys = pd.DataFrame(np.round(vectors, 12), index=points.index)
    vector_columns = list(keys.columns)
    keys["request_id"] = points.request_id
    keys["value"] = points[value_column]
    distinct = keys.groupby(["request_id", *vector_columns]).value.agg(["min", "max"])
    spreads = distinct["max"] - distinct["min"]
    affected = spreads.loc[spreads.gt(0)].groupby(level="request_id").max()
    return len(affected), len(affected) / request_count, affected.mean(), affected.max()


def run(config, output):
    model, pool = load_frozen_pool(config)
    groups = populations(pool)
    supported = groups["Risk-valid records"]
    points = groups["Pareto-optimal distinct points"].copy()
    request_count = supported.request_id.nunique()
    if not request_count:
        raise ValueError("No risk-valid requests")
    points["risk_percent"] = points.predicted_risk * 100
    time_vectors = partition(points[TIME], model.additional_time_minutes)
    risk = supported.predicted_risk * 100
    feature_groups = supported.groupby(["station", "planned_slack_seconds"]).predicted_risk.nunique()
    if feature_groups.gt(1).any():
        raise ValueError("Identical M2b features produced different saved risks")
    granularity = (supported.groupby(["station", "planned_slack_seconds", "predicted_risk"])
                   .size().rename("candidate_records").reset_index()
                   .sort_values("candidate_records", ascending=False))
    rows = []
    for name, knots in {"V1": model.risk_percent, **ALTERNATIVES}.items():
        risk_vectors = partition(points.risk_percent, knots)
        affected, rate, mean_spread, max_spread = collision_summary(
            points, risk_vectors, "risk_percent", request_count)
        shoulder_rates = []
        for mask in (points.risk_percent.le(knots[0]), points.risk_percent.ge(knots[-1])):
            _, shoulder_rate, _, _ = collision_summary(
                points.loc[mask], risk_vectors[mask], "risk_percent", request_count)
            shoulder_rates.append(shoulder_rate)
        joint_keys = pd.DataFrame(np.round(np.column_stack((time_vectors, risk_vectors)), 12),
                                  index=points.index)
        joint_keys["request_id"] = points.request_id
        joint = joint_keys.loc[joint_keys.duplicated(keep=False), "request_id"].nunique()
        means = partition(risk, knots).mean(axis=0)
        rows.append(dict(configuration=name, anchors=" / ".join(f"{knot:g}" for knot in knots),
                         all_lower=risk.le(knots[0]).mean(), all_upper=risk.ge(knots[-1]).mean(),
                         pareto_lower=points.risk_percent.le(knots[0]).mean(),
                         pareto_upper=points.risk_percent.ge(knots[-1]).mean(),
                         mean_low=means[0], mean_medium=means[1], mean_high=means[2],
                         eligible_requests=request_count, risk_affected=affected, risk_affected_rate=rate,
                         mean_risk_spread_pp=mean_spread, max_risk_spread_pp=max_spread,
                         lower_collision_rate=shoulder_rates[0], upper_collision_rate=shoulder_rates[1],
                         joint_affected=joint, joint_affected_rate=joint / request_count))
    results = pd.DataFrame(rows)
    percent = lambda value: f"{value:.2%}"
    decimal = lambda value: "—" if pd.isna(value) else f"{value:.4f}"
    report = [
        "# A4.4–A4.6｜风险锚点与联合碰撞", "",
        f"风险有效候选 {len(supported):,} 条，Pareto 去重点 {len(points):,} 个，风险有效请求 {request_count:,} 个。"
        " 固定时间锚点、候选、M2b 预测和 Fuzzy 规则，只在分析中替换风险锚点。", "",
        "## M2b 预测离散性", "",
        f"{len(supported):,} 条候选记录对应 {supported.route_id.nunique():,} 个不同路线 ID、"
        f"{len(feature_groups):,} 个换乘站＋计划余量组合和 {supported.predicted_risk.nunique():,} 个不同预测值。"
        " 相同输入组合的已保存风险均一致；不同请求共享候选或输入组合会重复计入直方图。", "",
        markdown_table(granularity.head(5), ["换乘站", "计划余量（秒）", "预测风险", "候选记录"],
                       [str, str, lambda value: f"{value:.5%}", lambda value: f"{value:,}"]), "",
        "## A4.4｜上下饱和率和平均隶属度", "",
        markdown_table(results.iloc[:, :9],
                       ["配置", "锚点（%）", "全部下饱和", "全部上饱和", "Pareto 下饱和",
                        "Pareto 上饱和", "平均 Low", "平均 Medium", "平均 High"],
                       [str, str, percent, percent, percent, percent, decimal, decimal, decimal]), "",
        "## A4.5–A4.6｜请求内碰撞", "",
        "在同一请求的 Pareto 去重点中，两个不同风险值有相同风险隶属向量，即风险碰撞；"
        "联合碰撞是两个不同时间–风险点的时间和风险隶属向量都相同，不要求两个风险原值不同。"
        "总风险碰撞按请求去重，不把上下肩比例直接相加。隶属度保留 12 位小数作浮点比较。"
        "跨度按每个受影响请求内最大的风险碰撞组跨度统计，单位为百分点。", "",
        markdown_table(results[["configuration", "lower_collision_rate", "upper_collision_rate",
                                "risk_affected", "risk_affected_rate", "mean_risk_spread_pp",
                                "max_risk_spread_pp", "joint_affected", "joint_affected_rate"]],
                       ["配置", "下肩碰撞", "上肩碰撞", "风险碰撞请求", "占比", "平均风险跨度", "最大风险跨度",
                        "联合碰撞请求", "占比"],
                       [str, percent, percent, str, percent, decimal, decimal, str, percent]), "",
        "碰撞变少只说明区分了更多预测输入，不证明概率更准确或推荐更好。"
        "小概率差异仍须考虑校准与实际决策意义；任何备选锚点都未替换 V1。", "",
    ]
    output.mkdir(parents=True, exist_ok=False)
    results.to_csv(output / "risk_anchor_comparison.csv", index=False)
    granularity.to_csv(output / "m2b_risk_granularity.csv", index=False)
    (output / "risk_anchor_sensitivity.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/risk_anchor_validation")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
