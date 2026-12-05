"""Check directional preference response for V1 and the T3 candidate."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from src.risk.prepare_dataset import ROOT
from .anchor_recommendation_sensitivity import paired_changes
from .time_anchor_sensitivity import ALTERNATIVES, markdown_table
from .validate_membership import load_frozen_pool


def transition_rows(pool, before, after):
    comparable = (before >= 0) & (after >= 0)
    first = pool.table.iloc[before[comparable]].reset_index(drop=True)
    second = pool.table.iloc[after[comparable]].reset_index(drop=True)
    known = first.prediction_supported & second.prediction_supported
    return pd.DataFrame({
        "request_id": pool.requests.loc[comparable, "request_id"].to_numpy(),
        "before_route": first.route_id,
        "after_route": second.route_id,
        "time_delta_minutes": second.travel_time_minutes - first.travel_time_minutes,
        "risk_delta_pp": (100 * (second.predicted_risk - first.predicted_risk)).where(known),
    })


def run(config, output):
    model, pool = load_frozen_pool(config)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    profiles = sorted(settings["preference_profiles"].items(), key=lambda pair: pair[1])
    summary, details, fastest = [], [], []
    for name, variant in (("V1", model), ("T3", replace(model, additional_time_minutes=ALTERNATIVES["T3"]))):
        memberships = pool.memberships(variant)
        winners = {label: pool.winners(variant.scores(*memberships, preference))
                   for label, preference in profiles}
        first = winners[profiles[0][0]]
        fastest_rows = transition_rows(pool, pool.b0, first)
        faster = fastest_rows.time_delta_minutes.abs().le(1e-9)
        fastest.append((name, len(fastest_rows), int(faster.sum()), faster.mean(),
                        fastest_rows.time_delta_minutes.mean()))
        for (before, _), (after, _) in zip(profiles, profiles[1:]):
            rows = transition_rows(pool, winners[before], winners[after])
            rows = rows.assign(configuration=name, before_profile=before, after_profile=after)
            details.append(rows)
            risk = rows.risk_delta_pp.dropna()
            time = rows.time_delta_minutes
            summary.append({
                "configuration": name, "transition": f"{before} → {after}",
                **paired_changes(pool, winners[before], winners[after]),
                "risk_increases": int(risk.gt(1e-9).sum()),
                "risk_decreases": int(risk.lt(-1e-9).sum()),
                "time_decreases": int(time.lt(-1e-9).sum()),
            })
    table = pd.DataFrame(summary)
    fastest_table = pd.DataFrame(fastest, columns=["configuration", "requests", "fastest_time_count",
                                                 "fastest_time_rate", "mean_extra_minutes"])
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / "preference_transitions.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(output / "preference_request_deltas.csv", index=False)
    fastest_table.to_csv(output / "time_first_fastest.csv", index=False)
    report = [
        "# V1 与 T3 的偏好一致性", "",
        "固定候选、M2b 预测、风险锚点和规则；逐请求配对相邻偏好。变化为更高可靠性偏好减去原偏好。"
        "风险方向只在两次选择都有预测时计算。使用 1e-9 容差判断变化。", "",
        markdown_table(table[["configuration", "transition", "n_comparable", "fraction_changed",
                              "risk_comparable", "risk_increases", "risk_decreases", "time_decreases",
                              "mean_time_delta_minutes", "mean_risk_delta_pp"]],
                       ["配置", "偏好切换", "配对请求", "换选率", "风险可比", "风险升高", "风险降低",
                        "时间缩短", "平均时间变化（分钟）", "平均风险变化（百分点）"],
                       [str, str, str, lambda value: f"{value:.2%}", str, str, str, str,
                        lambda value: f"{value:+.3f}", lambda value: f"{value:+.4f}"]), "",
        "## 时间优先是否选择最快路线", "",
        "只比较计划耗时，同耗时的不同路线也算最快。若产品要求时间优先必须最快，此项应达到 100%；"
        "若允许时间换风险，应约定可接受的额外时间，而不能从本实验推断乘客偏好。", "",
        markdown_table(fastest_table, ["配置", "请求数", "选到最快", "占比", "平均额外时间（分钟）"],
                       [str, str, str, lambda value: f"{value:.2%}", lambda value: f"{value:.3f}"]), "",
        "这是三个离散偏好档位在冻结候选集上的方向性诊断，不证明连续偏好单调、概率准确或乘客偏好得到验证。", "",
    ]
    (output / "preference_consistency.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/anchor_preference_consistency")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
