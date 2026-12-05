"""Compare Top-1 choices under frozen candidates, risks, and fuzzy rules."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from src.risk.prepare_dataset import ROOT
from src.scoring.fuzzy.experiments import winner_change
from .risk_anchor_sensitivity import ALTERNATIVES as RISK_ALTERNATIVES
from .time_anchor_sensitivity import ALTERNATIVES as TIME_ALTERNATIVES, markdown_table
from .validate_membership import load_frozen_pool


def paired_changes(pool, baseline, alternative):
    metrics = winner_change(baseline, alternative)
    comparable = (baseline >= 0) & (alternative >= 0)
    before = pool.table.iloc[baseline[comparable]].reset_index(drop=True)
    after = pool.table.iloc[alternative[comparable]].reset_index(drop=True)
    changed = baseline[comparable] != alternative[comparable]
    risk_valid = before.prediction_supported & after.prediction_supported
    time_delta = after.travel_time_minutes - before.travel_time_minutes
    risk_delta = 100 * (after.predicted_risk - before.predicted_risk)
    return {
        **metrics, "risk_comparable": int(risk_valid.sum()),
        "mean_time_delta_minutes": time_delta.mean(),
        "mean_risk_delta_pp": risk_delta.loc[risk_valid].mean(),
        "mean_changed_time_delta_minutes": time_delta.loc[changed].mean(),
        "mean_changed_risk_delta_pp": risk_delta.loc[changed & risk_valid].mean(),
        "pareto_dominated_selected": int(pd.Series(pool.pareto[alternative[comparable]]).sum()),
    }


def run(config, output):
    model, pool = load_frozen_pool(config)
    profiles = yaml.safe_load(config.read_text(encoding="utf-8"))["preference_profiles"]
    time_options = {"V1": model.additional_time_minutes, "T3": TIME_ALTERNATIVES["T3"]}
    risk_options = {"V1": model.risk_percent, "R1": RISK_ALTERNATIVES["R1"]}
    base_memberships = pool.memberships(model)
    baseline = {profile: pool.winners(model.scores(*base_memberships, preference))
                for profile, preference in profiles.items()}
    rows = []
    for time, risk in product(time_options, risk_options):
        variant = replace(model, additional_time_minutes=time_options[time], risk_percent=risk_options[risk])
        memberships = pool.memberships(variant)
        for profile, preference in profiles.items():
            winners = pool.winners(variant.scores(*memberships, preference))
            rows.append({"time": time, "risk": risk, "profile": profile,
                         **paired_changes(pool, baseline[profile], winners)})
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / "top1_anchor_comparison.csv", index=False)
    fields = ["time", "risk", "profile", "n_changed", "fraction_changed", "mean_time_delta_minutes",
              "mean_risk_delta_pp", "mean_changed_time_delta_minutes", "mean_changed_risk_delta_pp",
              "pareto_dominated_selected"]
    decimal = lambda value: "—" if pd.isna(value) else f"{value:+.4f}"
    report = [
        "# Fuzzy 锚点的 Top-1 推荐敏感性", "",
        "固定候选、M2b 风险、偏好档位、规则及原排序的平局与缺失风险处理。"
        "使用全部风险支持的候选进行评分，不预先按 Pareto 筛掉选项。"
        "每项变化均与同一偏好档位下的 V1 时间＋V1 风险比较。", "",
        "时间差为新路线减基线（分钟）；风险差为新路线减基线（百分点）。"
        "风险均值仅使用两端均有预测的请求；换选均值只看 Top-1 路线发生变化的请求。", "",
        markdown_table(table[fields], ["时间锚点", "风险锚点", "偏好", "换选数", "换选率",
                                       "全体时间差", "全体风险差", "换选时间差", "换选风险差", "被支配推荐数"],
                       [str, str, str, str, lambda value: f"{value:.2%}",
                        decimal, decimal, decimal, decimal, str]), "",
        "这是冻结候选集上的探索性比较。风险差是 M2b 预测差，不是历史观察到的改善。"
        "未重训模型，也未修改默认配置；任何新锚点仍需独立日期验证。", "",
    ]
    (output / "top1_anchor_sensitivity.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/anchor_recommendation_sensitivity")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
