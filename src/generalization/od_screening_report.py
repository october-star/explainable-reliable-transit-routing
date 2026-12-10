"""Export the OD screening decisions, denominators and comparisons."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def write_figures(directory, summary, overlap):
    directory.mkdir()
    summary = summary.sort_values("n_unique_supported_tight_events")
    y = np.arange(len(summary))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 5.3), sharey=True, layout="constrained")
    left.barh(y, summary.n_unique_tight_bern, color="#236390", label="Bern")
    left.barh(y, summary.n_unique_tight_olten, left=summary.n_unique_tight_bern, color="#188570", label="Olten")
    left.set(yticks=y, yticklabels=summary.od, xlabel="Novel supported short-slack transfers")
    left.legend(frameon=False)
    right.barh(y, summary.transfer_only_tradeoff_rate * 100, color="#abc1d1", label="Transfers only")
    right.barh(y, summary.competitive_tradeoff_rate * 100, color="#236390", label="With direct competition")
    right.set(xlim=(0, 105), xlabel="Requests with a meaningful trade-off (%)")
    right.legend(frameon=False, loc="lower right")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.18)
    fig.suptitle("Seven-day OD screening")
    fig.savefig(directory / "od_diversity_comparison.png", dpi=170)
    plt.close(fig)

    cells = overlap.pivot(index="od", columns="comparison_od", values="jaccard")
    order = overlap.od.unique()
    cells = cells.reindex(index=order, columns=order)
    fig, ax = plt.subplots(figsize=(10.8, 7.8), layout="constrained")
    heatmap = ax.imshow(cells, vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=range(len(cells)), yticks=range(len(cells)), xticklabels=cells.columns,
           yticklabels=cells.index, title="Overlap of planned transfer events")
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="left", rotation_mode="anchor")
    for i, row in enumerate(cells.to_numpy()):
        for j, value in enumerate(row):
            if value > 0 and i != j:
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > 0.55 else "#1b2530")
    fig.colorbar(heatmap, ax=ax, fraction=0.035, label="Intersection / union")
    fig.savefig(directory / "od_overlap_heatmap.png", dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def write_outputs(output, plan, manifest, requests, routes, events, rounds, selections, overlap, memberships):
    summary = rounds.loc[rounds["round"].eq("risk")].drop(columns="round")
    summary.to_csv(output / "od_screening_summary.csv", index=False)
    rounds.to_csv(output / "marginal_selection_rounds.csv", index=False)
    overlap.to_csv(output / "od_overlap_matrix.csv", index=False)
    memberships.to_csv(output / "membership_distribution.csv", index=False)
    events.to_parquet(output / "unique_transfers.parquet", index=False)
    routes.to_parquet(output / "scheduled_itineraries.parquet", index=False)
    requests.to_parquet(output / "request_opportunities.parquet", index=False)
    daily = requests.assign(
        has_direct=requests.n_direct.gt(0), supported_transfer=requests.n_supported_transfers.gt(0),
    ).groupby(["od", "service_date"], as_index=False).agg(
        n_requests=("od", "size"), n_with_direct=("has_direct", "sum"),
        n_with_supported_transfer=("supported_transfer", "sum"),
        n_transfer_only_tradeoff=("transfer_only_tradeoff", "sum"),
        n_competitive_tradeoff=("competitive_tradeoff", "sum"),
    )
    daily.to_csv(output / "tradeoff_opportunities.csv", index=False)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    selected = json.loads(pd.DataFrame(selections).to_json(orient="records", double_precision=15))
    (output / "selected_od_pairs.json").write_text(
        json.dumps({"baseline_ods": plan["baseline_ods"], "selected": selected}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(output, plan, summary, selections, overlap, len(requests))
    write_figures(output / "figures", summary, overlap)


def write_report(output, plan, summary, selections, overlap, n_requests):
    lines = ["# 七日 OD 多样性筛选", "",
             f"**{plan['start']} 至 {plan['end']}。** 共回放 {n_requests:,} 个合成请求，"
             "覆盖两条已用 OD 和八条候选 OD。筛选依据为计划 GTFS 和冻结 M2b 的预测。", "",
             "## 入选线路", ""]
    for result in selections:
        role = "风险验证优先" if result["role"] == "risk" else "路线决策优先"
        lines.append(f"- **{role} · {result['od']}。** 边际新增 {result['n_unique_supported_events']:,} 个"
                     f"受支持换乘，其中短余量 {result['n_unique_supported_tight_events']:,} 个。"
                     f"有 {result['n_unique_timetable_patterns']:,} 种车次与时刻组合，"
                     f"涉及至少一个边际新增事件的有效权衡请求占 {result['marginal_tradeoff_rate']:.1%}。")
    if len(selections) == 2:
        first, second = selections
        shared = overlap.loc[overlap.od.eq(first["od"]) & overlap.comparison_od.eq(second["od"]), "n_shared"].iat[0]
        lines.extend(["", f"两个入选方向共享 {shared:,} 个计划换乘事件。"
                      "两条线路请求中，所有换乘候选均受 M2b 支持的比例"
                      f"分别为 {first['requests_fully_supported_transfer_rate']:.1%} 和 "
                      f"{second['requests_fully_supported_transfer_rate']:.1%}。"
                      "有效权衡率使用至少两条受支持候选即可构成权衡的请求。"])
    if len(selections) < 2:
        lines.append("- 通过各角色预设门槛的线路不足两条。")
    lines.extend(["", "## 八条候选的对照", "",
                  "| OD | 计划换乘 | 相对旧两条 OD 的独有比例 | 独有且受支持 | 独有短余量 Bern / Olten | 事件支持率 | 有效权衡率 | 周末有效权衡率 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.od} | {row.n_events:,} | {row.unique_ratio:.1%} | {row.n_unique_supported_events:,} | "
                     f"{row.n_unique_tight_bern} / {row.n_unique_tight_olten} | {row.prediction_coverage:.1%} | "
                     f"{row.competitive_tradeoff_rate:.1%} | {row.weekend_competitive_tradeoff_rate:.1%} |")
    gate = plan["selection"]
    lines.extend(["", "## 计算口径", "",
                  "- 基准换乘集合是 Biel/Bienne → Luzern 和 Neuchâtel → Luzern 当日事件的并集。"
                  "换乘按运营日、两端车次停站与最小换乘时间去重。另统计进站和出站事件均未在基准中出现的换乘数量。",
                  f"- 风险候选门槛为独有比例 ≥{gate['minimum_unique_transfer_ratio']:.0%}、"
                  f"独有事件 ≥{gate['minimum_unique_events']}、事件级支持率 ≥{gate['minimum_prediction_coverage']:.0%}。"
                  "风险角色按受支持的独有短余量数量排序。短余量上端取 Bern 10 分钟、Olten 5 分钟。",
                  f"- 决策角色还要求有效权衡请求率 ≥{gate['minimum_tradeoff_request_rate']:.0%}。"
                  "选定风险 OD 后，先将其事件纳入基准，再按涉及边际新增事件的有效权衡率排序。"
                  "并列时优先不同车次与时刻组合较多者。",
                  "- 有效权衡用全体网格请求作分母。参与比较的两条换乘路线须位于时间–预测风险的 Pareto 前沿，"
                  f"且至少相差 {plan['minimum_extra_time_seconds']} 秒和 {plan['minimum_predicted_risk_gap_pp']} 个百分点。"
                  "同一请求中，到达时间达到或晚于最快直达路线的换乘路线从两条换乘路线的权衡统计中剔除。"
                  "直达作为计划时刻参照。", "",
                  "历史时间不足事件数量及风险校准留到冻结 OD 后的 IST 评价。", "",
                  "## 输出", "",
                  "- [筛选汇总](od_screening_summary.csv) · [两轮边际排序](marginal_selection_rounds.csv) · "
                  "[入选线路](selected_od_pairs.json)",
                  "- [逐日权衡机会](tradeoff_opportunities.csv) · [隶属区间分布](membership_distribution.csv)",
                  "- [事件重叠矩阵](od_overlap_matrix.csv) · [换乘多样性图](figures/od_diversity_comparison.png) · "
                  "[重叠热图](figures/od_overlap_heatmap.png)", "",
                  "## 复跑", "", "```sh",
                  "python -m src.generalization.od_screening --output results/od_screening/rerun_20261116_20261122",
                  "```", ""])
    (output / "od_selection_report.md").write_text("\n".join(lines), encoding="utf-8")
