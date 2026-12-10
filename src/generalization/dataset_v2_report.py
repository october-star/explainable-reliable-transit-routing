"""Write the Dataset V2 construction and acceptance summary."""

import pandas as pd

ROLE_NAMES = {
    "original_reference": "原始基准",
    "near_domain_generalization": "近域迁移",
    "bern_risk_validation": "Bern 风险验证",
    "decision_generalization": "路线决策迁移",
}
SPLIT_NAMES = {"all": "全窗口", "reference_test": "参考测试期", "external_test": "扩展测试期"}


def percent(value):
    return "—" if pd.isna(value) else f"{value:.2%}"


def number(value, places=2):
    return "—" if pd.isna(value) else f"{value:.{places}f}"


def write_summary(directory, manifest, selection, coverage, labels):
    row_counts = manifest["table_rows"]
    windows = manifest["evaluation_periods"]
    original, external = windows["reference_test"], windows["external_test"]
    checks = manifest["checks"]
    n_dates = len(manifest["inputs"])
    lines = [
        "# Dataset V2 · 数据构建与基础验证", "",
        f"冻结了 **{len(selection['ods'])} 条 OD、{n_dates} 个运营日**，得到 "
        f"**{row_counts['planned_transfers.parquet']:,} 个唯一换乘事件**、"
        f"{row_counts['requests.parquet']:,} 个合成请求和 "
        f"{row_counts['candidate_routes.parquet']:,} 条请求–候选关系。", "",
        "这五项工作覆盖了选线、计划候选、严格历史标签、预测支持边界和可读性检查。"
        "换乘事件去重显式保留 OD 归属，预测支持状态留在计划侧，风险与排序程序按各自口径读取。", "",
        "## 冻结范围", "",
        "| OD | 角色 |",
        "|---|---|",
    ]
    lines.extend(f"| {item['od_id']} | {ROLE_NAMES[item['role']]} |" for item in selection["ods"])
    if selection["decision_status"] != "selected":
        lines.extend(["", "按冻结门槛筛选后，暂无候选通过路线决策角色门槛。"])
    else:
        chosen = next(item["od_id"] for item in selection["ods"] if item["role"] == "decision_generalization")
        row = next(item for item in selection["decision_candidates"] if item["od"] == chosen)
        lines.extend(["", f"把 Solothurn → Thun 纳入基准后，{chosen} 在筛选周边际新增 "
                      f"{row['n_unique_supported_events']:,} 个受支持换乘，"
                      f"涉及边际新增事件的有效权衡率为 {row['marginal_tradeoff_rate']:.1%}。"])
    lines.extend(["", f"参考测试期为 **{original['start']} 至 {original['end']}**，"
                  f"扩展测试期为 **{external['start']} 至 {external['end']}**。"
                  "训练和验证继续使用冻结的 V1 文件及原日期切分。参考测试周参与 OD 筛选，"
                  "扩展期与上一轮 Experiment D 的日期部分重合。两个窗口均与 V1 训练、验证事件无交集。", "",
                  "## 历史标签与换乘规模", "",
                  "| 范围 | 计划换乘 | 严格时间标签 | 历史已知标签率 | 时间不足 | 其中受支持 | 取消 | 未停站 | 未知 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    display = labels.loc[labels.od_id.eq("all") & (
        labels.station.eq("all") | (labels.split.eq("external_test") & ~labels.station.eq("all"))
    )]
    for row in display.itertuples(index=False):
        name = SPLIT_NAMES[row.split] + (f" · {row.station}" if row.station != "all" else "")
        lines.append(f"| {name} | {row.n_events:,} | {row.n_timing_labelled:,} | "
                     f"{percent(row.historical_label_coverage)} | {row.n_insufficient_time:,} | "
                     f"{row.n_insufficient_time_supported:,} | "
                     f"{row.n_cancelled:,} | {row.n_skipped_stop:,} | {row.n_unknown:,} |")
    lines.extend(["", "严格时间标签要求两端时刻均严格匹配且状态为 REAL。实际发车时间减实际到站时间，再减最小换乘时间，"
                  "负值记为时间不足。未停站在 Dataset V2 中记为 `skipped_stop`。历史已知标签率包含取消和未停站。", "",
                  "| OD | 全窗口唯一换乘 | 其中该 OD 独有 | 扩展期唯一换乘 | 扩展期时间不足 |",
                  "|---|---:|---:|---:|---:|"])
    scopes = labels.loc[labels.station.eq("all") & labels.od_id.ne("all")].set_index(["split", "od_id"])
    for item in selection["ods"]:
        od = item["od_id"]
        total = scopes.loc[("all", od)]
        out = scopes.loc[("external_test", od)]
        lines.append(f"| {od} | {total.n_events:,} | {total.n_od_exclusive:,} | "
                     f"{out.n_events:,} | {out.n_insufficient_time:,} |")
    overlap = selection["evaluation_overlap"]
    nonzero = [(item["od"], item["comparison_od"], item["n_shared"]) for item in overlap
               if item["od"] < item["comparison_od"] and item["n_shared"]]
    lines.extend(["", "跨 OD 共享事件在全窗口汇总只计一次。各 OD 表保留该线路的事件分母。", ""])
    if nonzero:
        lines.extend(f"- {left} 与 {right} 共享 {count:,} 个计划换乘。" for left, right, count in nonzero)
    lines.extend(["", "## 冻结 M2b 支持边界", ""])
    ranges = manifest["models"]["M2b"]["support_seconds"]
    bounds = "，".join(f"{station} {minimum/60:g}–{maximum/60:g} 分钟"
                      for station, (minimum, maximum) in ranges.items())
    holdout = display.loc[display.split.eq("external_test") & display.station.eq("all")].iloc[0]
    lines.extend([f"站点计划余量支持域为 {bounds}。域外事件保留空概率、支持标志和原因。"
                  f"扩展测试期的 {holdout.n_insufficient_time:,} 个时间不足事件中，"
                  f"{holdout.n_insufficient_time_supported:,} 个可以参与冻结模型的概率评价，"
                  f"{holdout.n_insufficient_time_below_support_minimum:,} 个低于所在站的计划余量下限。", "",
                  "| 范围 | 事件支持率 | 至少一个候选受支持 | 全部候选受支持 | 最快候选受支持 | 剔除域外候选的平均加时（分钟） |",
                  "|---|---:|---:|---:|---:|---:|"])
    event = coverage.loc[coverage.metric_level.eq("event") & coverage.station.eq("all")].set_index(["split", "od_id"])
    request = coverage.loc[coverage.metric_level.eq("request")].set_index(["split", "od_id"])
    for split, od in [("all", "all"), ("external_test", "all")] + [("external_test", item["od_id"]) for item in selection["ods"]]:
        op, rp = event.loc[(split, od)], request.loc[(split, od)]
        name = SPLIT_NAMES[split] + (f" · {od}" if od != "all" else "")
        lines.append(f"| {name} | {percent(op.event_prediction_coverage)} | {percent(rp.any_supported_request_coverage)} | "
                     f"{percent(rp.full_request_prediction_coverage)} | {percent(rp.fastest_prediction_coverage)} | "
                     f"{number(rp.mean_exclusion_cost_minutes)} |")
    lines.extend(["", "前两项请求覆盖以全请求网格为分母。最快候选覆盖以已有合格计划候选的请求为分母。"
                  "加时为最快受支持候选与最快计划候选的时间差，在有受支持候选的请求上统计，含零加时。"
                  "没有受支持候选的请求保留空加时并单独计数。", "",
                  "## 基础 Brier Score", "",
                  "| 范围 | 共同有效事件 | 其中时间不足 | M0 | M2b |",
                  "|---|---:|---:|---:|---:|"])
    for item in checks["risk"]["brier_score"]:
        lines.append(f"| {SPLIT_NAMES[item['split']]} | {item['n_common_events']:,} | {item['n_insufficient_time']:,} | "
                     f"{number(item['M0'], 6)} | {number(item['M2b'], 6)} |")
    lines.extend(["", "两项分数在相同的去重、严格时间标签和 M2b 支持域内事件上计算。M0 固定为 V1 训练集发生率。", "",
                  "## 关联与程序验收", "",
                  f"- 原始 OD 的 {manifest['reference_events_reproduced']:,} 个参考测试事件及历史标签已逐条复现。"
                  "计划及历史事件的 `transfer_id` 均唯一，OD 映射表保留共享归属。",
                  "- 候选表只含计划字段和冻结预测。按同一请求范围完成排序后，再按 `transfer_id` 关联历史结果。",
                  f"- Numeric 和 Fuzzy 各抽查了 {checks['numeric']['n_checked_requests']:,} 个请求，覆盖每个 OD、"
                  "运营日和已出现的覆盖状态。现有打分及历史关联函数通过。",
                  "", "```sh",
                  "python -m src.risk.run_experiment --dataset-v2 dataset_v2",
                  "python -m src.scoring.run_experiment --dataset-v2 dataset_v2",
                  "python -m src.scoring.fuzzy.run_experiment --dataset-v2 dataset_v2", "```", "",
                  "从清单中的原始快照重建时，先运行 `python -m src.generalization.dataset_v2_replay`，"
                  "再运行 `python -m src.generalization.dataset_v2 --output /tmp/dataset_v2_rerun`。", "",
                  "[运行清单](dataset_manifest.json) · [选线及跨 OD 重叠](selected_od_pairs.json) · "
                  "[支持审计](prediction_support_summary.csv) · [标签统计](label_distribution.csv)", ""])
    (directory / "dataset_v2_summary.md").write_text("\n".join(lines), encoding="utf-8")
