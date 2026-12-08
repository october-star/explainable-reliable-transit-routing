"""Select prespecified examples and render the Experiment D result summary."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASE_NAMES = {
    "benefit": "少量加时、明显降险",
    "cost": "较多加时、有限降险",
    "disagreement": "接近时间预算下的策略分歧",
    "boundary": "锚点调整触发换选",
}
POLICY_COLORS = {"N1": "#21447a", "F0": "#8b571f", "F1": "#168475"}
POLICY_MARKERS = {"F0": ("s", 125), "F1": ("o", 75), "N1": ("o", 24)}


def collect_cases(group, candidates, events, routing, thresholds):
    picks = routing["recommendations"]
    fastest = picks[picks.policy.eq("B0") & picks.predicted_risk.notna()]
    fields = ["route_id", "transfer_id", "travel_time_minutes", "predicted_risk"]
    base = fastest.set_index("request_id")[fields].add_prefix("base_")
    options = candidates.loc[candidates.prediction_supported].merge(
        base, on="request_id", how="inner", validate="many_to_one"
    )
    options["extra_minutes"] = options.travel_time_minutes - options.base_travel_time_minutes
    options["risk_drop_pp"] = (options.base_predicted_risk - options.predicted_risk) * 100
    cases = {
        "benefit": options.loc[options.extra_minutes.gt(0)
                               & options.extra_minutes.le(thresholds["clear_benefit_max_extra_minutes"])
                               & options.risk_drop_pp.ge(thresholds["clear_benefit_min_risk_drop_pp"])],
        "cost": options.loc[options.extra_minutes.ge(thresholds["high_cost_min_extra_minutes"])
                            & options.risk_drop_pp.gt(0)
                            & options.risk_drop_pp.le(thresholds["high_cost_max_risk_drop_pp"])],
    }
    pairs, budgets, switches = (routing[key] for key in ("budget_pairs", "budget_comparison", "anchor_switches"))
    if pairs.empty:
        cases["disagreement"] = pd.DataFrame()
    else:
        close = budgets.loc[budgets.time_delta_minutes.abs().le(thresholds["numeric_budget_match_max_gap_minutes"]), "profile"]
        pairs = pairs.loc[pairs.fuzzy_route_id.ne(pairs.numeric_route_id) & pairs.profile.isin(close)]
        cases["disagreement"] = pairs.rename(columns={
            "numeric_route_id": "base_route_id", "fuzzy_route_id": "route_id",
            "numeric_transfer_id": "base_transfer_id", "fuzzy_transfer_id": "transfer_id",
            "numeric_minutes": "base_travel_time_minutes", "fuzzy_minutes": "travel_time_minutes",
            "numeric_risk": "base_predicted_risk", "fuzzy_risk": "predicted_risk",
        })
    cases["boundary"] = switches.rename(columns={f"new_{field}": field for field in fields})
    by_event = events.set_index("transfer_id").label
    selected = []
    for category, eligible in cases.items():
        record = {"group": group, "case": category, "eligible_requests": int(eligible.request_id.nunique())
                  if not eligible.empty else 0, "unique_event_pairs": 0}
        if not eligible.empty:
            unique = eligible.sort_values(["service_date", "request_id", "base_route_id", "route_id"])
            unique = unique.drop_duplicates(["base_transfer_id", "transfer_id"])
            item = unique.iloc[0]
            record.update({"unique_event_pairs": len(unique), "request_id": item.request_id,
                           "service_date": item.service_date,
                           **{field: item[field] for field in fields + [f"base_{name}" for name in fields]},
                           "base_label": by_event.get(item.base_transfer_id), "label": by_event.get(item.transfer_id),
                           "profile": item.get("profile"), "parameter": item.get("parameter")})
        selected.append(record)
    return selected


def format_value(value, places=2):
    return "—" if pd.isna(value) else f"{value:.{places}f}"


def format_percent(value):
    return "—" if pd.isna(value) else f"{100 * value:.2f}%"


def write_case_report(directory, cases, thresholds):
    path = directory / "representative_cases.md"
    intro = ["# Experiment D 展示案例", "",
             "候选按预设条件筛选，在每类、每个实验组取日期和请求键排序后的首个唯一换乘对。"
             "IST 标签在选择后附注。预测风险仅指换乘时间不足。", "",
             f"少量加时定义为最多 {thresholds['clear_benefit_max_extra_minutes']} 分钟，"
             f"且预测风险下降至少 {thresholds['clear_benefit_min_risk_drop_pp']} 个百分点。"
             f"较多加时从 {thresholds['high_cost_min_extra_minutes']} 分钟起，"
             f"对应的预测风险降幅最多为 {thresholds['high_cost_max_risk_drop_pp']} 个百分点。"
             f"策略分歧要求 Fuzzy 与 Numeric 的组内平均时间差至多 "
             f"{thresholds['numeric_budget_match_max_gap_minutes']} 分钟，且两者选中不同路线。", "",
             "| 组别 | 案例 | 符合请求 | 唯一换乘对 | 运营日 | 计划总时间（分） | 预测风险（%） | IST 标签 |",
             "|---|---|---:|---:|---|---|---|---|"]
    for case in cases:
        timing = "—"
        risk = "—"
        labels = "—"
        if case["unique_event_pairs"]:
            timing = f"{case['base_travel_time_minutes']:.1f} → {case['travel_time_minutes']:.1f}"
            risk = f"{100 * case['base_predicted_risk']:.3f} → {100 * case['predicted_risk']:.3f}"
            labels = f"{case['base_label']} → {case['label']}"
        intro.append(f"| {case['group']} | {CASE_NAMES[case['case']]} | {case['eligible_requests']:,} | "
                     f"{case['unique_event_pairs']:,} | {case.get('service_date', '—')} | {timing} | {risk} | {labels} |")
    if cases:
        pd.DataFrame(cases).to_csv(directory / "representative_cases.csv", index=False)
    else:
        intro.extend(["", "当前输出尚未覆盖新日期。"])
    path.write_text("\n".join(intro) + "\n", encoding="utf-8")


def write_figures(directory, tables):
    directory.mkdir()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.dpi": 160})
    frontier = tables["time_risk_frontier"]
    calibration = tables["calibration"]
    ordered = sorted(frontier.group.unique())
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), squeeze=False, layout="constrained", sharex=True, sharey=True)
    for group, ax in zip(ordered, axs.flat):
        for model, batch in frontier[frontier.group.eq(group)].groupby("model"):
            points = batch[["mean_extra_time_vs_b0_minutes", "mean_predicted_risk"]].dropna().drop_duplicates()
            points = points.sort_values("mean_extra_time_vs_b0_minutes")
            marker, size = POLICY_MARKERS[model]
            color = POLICY_COLORS[model]
            ax.scatter(points.mean_extra_time_vs_b0_minutes, points.mean_predicted_risk * 100,
                       label=model, marker=marker, s=size, edgecolor=color,
                       facecolor=color if model == "N1" else "none", linewidth=1.15)
        ax.set(title=group, xlabel="Added minutes vs fastest", ylabel="Predicted timing risk (%)")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    for ax in list(axs.flat)[len(ordered):]:
        ax.set_visible(False)
    fig.suptitle("Time and predicted risk on the common supported requests")
    fig.savefig(directory / "time_risk_by_od.png")
    plt.close(fig)

    model = calibration.loc[calibration.model.eq("M2b") & calibration.axis.eq("station") & calibration.n.gt(0)]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), squeeze=False, layout="constrained")
    for group, ax in zip(ordered, axs.flat):
        subset = model[model.group.eq(group)]
        highest = float(np.nanmax(subset[["observed_risk", "mean_predicted_risk"]].to_numpy())) * 100 if len(subset) else 0
        limit = max(0.5, highest * 1.15)
        ax.plot([0, limit], [0, limit], "--", color="#96a0ac", linewidth=0.9)
        for station, batch in subset.groupby("level"):
            ax.scatter(batch.mean_predicted_risk * 100, batch.observed_risk * 100,
                       label=station, alpha=0.75, s=np.sqrt(batch.n) * 5)
        ax.set(title=group, xlabel="Mean predicted risk (%)", ylabel="Observed shortfall (%)",
               xlim=(-0.02 * limit, limit), ylim=(-0.02 * limit, limit))
        if len(subset):
            ax.legend(frameon=False)
    for ax in list(axs.flat)[len(ordered):]:
        ax.set_visible(False)
    fig.suptitle("M2b calibration by station · marker area scales with the square root of event count")
    fig.savefig(directory / "calibration_by_station.png")
    plt.close(fig)

    anchors = tables["anchor_sensitivity"]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    x = np.arange(len(ordered))
    for i, (parameter, batch) in enumerate(anchors.groupby("parameter")):
        values = batch.set_index("group").request_switch_rate.reindex(ordered) * 100
        label = "Time peak 5 → 7 min" if parameter.startswith("additional") else "High-risk anchor 5 → 4%"
        ax.bar(x + (i - 0.5) * 0.32, values, 0.32, label=label, color=("#4172a6", "#15977e")[i])
    ax.set_xticks(x, ordered)
    ax.set(ylabel="Top-1 switch rate (%)", title="Recommendation sensitivity to the two frozen perturbations")
    ax.legend(frameon=False)
    fig.savefig(directory / "preference_sensitivity_by_od.png")
    plt.close(fig)

    predictions = tables["risk_predictions"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), squeeze=False, layout="constrained", sharey=True)
    for group, ax in zip(ordered, axs.flat):
        batch = predictions[predictions.group.eq(group)]
        days = sorted(batch.service_date.unique())
        failed = batch.loc[batch.label.eq("insufficient_time")].groupby(["service_date", "event_overlap"]).size()
        counts = failed.unstack(fill_value=0).reindex(index=days, columns=["shared", "od_only"], fill_value=0)
        x = np.arange(len(days))
        ax.bar(x, counts.shared, label="Shared across ODs", color="#70849a")
        ax.bar(x, counts.od_only, bottom=counts.shared, label="OD only", color="#15977e")
        labels = pd.to_datetime(days).strftime("%m/%d")
        ax.set_xticks(x[::2], labels[::2])
        ax.set(title=group, ylabel="Unique timing shortfalls")
        ax.legend(frameon=False, fontsize=8)
        ax.yaxis.get_major_locator().set_params(integer=True)
    for ax in list(axs.flat)[len(ordered):]:
        ax.set_visible(False)
    fig.suptitle("Observed timing shortfalls by operating day and event overlap")
    fig.savefig(directory / "risk_distribution.png")
    plt.close(fig)


def main_findings(overview, risk, tables):
    primary = overview.set_index("group").loc[["D-E2", "D-E4"]]
    novel = risk.loc[risk.group.eq("D-E4") & risk.axis.eq("event_overlap")
                     & risk.level.eq("od_only") & risk.model.eq("M2b")]
    lines = ["## 主要发现", ""]
    skills = "、".join(primary.brier_skill_score.where(primary.n_domain_shortfall.gt(0)).map(format_percent))
    lines.append(f"- **风险迁移。** 原 OD 与新 OD 在新日期的 M2b Brier Skill Score 分别为 {skills}。"
                 "区间基于各自运营日的配对重采样。")
    if (primary.brier_delta_vs_M0_ci_low.le(0) & primary.brier_delta_vs_M0_ci_high.ge(0)).all():
        lines[-1] += "两组的 ΔBrier 区间均跨零，样本仍不足以确认 M2b 在新日期有稳定优势。"
    if not novel.empty:
        row = novel.iloc[0]
        lines.append(f"- **新换乘的证据。** 新 OD 有 {row.n_scheduled:,} 个独有计划换乘，"
                     f"{row.n_labelled:,} 个可标注，其中 {row.n_insufficient_time} 个时间不足。"
                     "独有事件的计数是解读跨 OD 结果的分母。")
    budget = tables["budget_comparison"]
    original = budget.loc[budget.group.eq("D-E2")]
    reliability = budget.loc[budget.group.eq("D-E4") & budget.profile.eq("reliability_first")]
    if not original.empty and not reliability.empty and original.n_different_routes.eq(0).all():
        new = reliability.iloc[0]
        lines.append("- **路线决策。** 原 OD 的三档 Fuzzy 推荐都可由相应时间上限内的 Numeric 设置复现。"
                     f"新 OD 的可靠性优先档改变 {new.n_different_routes:,} 个请求的推荐，"
                     f"Fuzzy 平均时间差为 {new.time_delta_minutes:+.2f} 分钟，"
                     f"预测风险差为 {new.risk_delta_pp:+.3f} 个百分点，"
                     f"配对历史时间可行率之差为 {new.timing_feasibility_delta_pp:.3f} 个百分点。")
    switches = tables["anchor_sensitivity"].pivot(index="group", columns="parameter", values="request_switch_rate")
    time = switches.loc[["D-E2", "D-E4"], "additional_time_minutes[1]"].map(format_percent)
    probability = switches.loc[["D-E2", "D-E4"], "risk_percent[2]"].map(format_percent)
    lines.append(f"- **锚点敏感性。** 时间锚点扰动在两个 OD 的换选率分别为 {time.iloc[0]} 和 {time.iloc[1]}，"
                 f"风险锚点扰动分别为 {probability.iloc[0]} 和 {probability.iloc[1]}。"
                 "两条 OD 的候选结构对同一扰动表现出不同的敏感度。")
    return [*lines, ""]


def write_report(directory, summary, tables, cases):
    risk = tables["risk_model_comparison"]
    overview = risk.loc[risk.axis.eq("all") & risk.model.eq("M2b")].sort_values("group")
    reference = summary["checks"]["reference_reproduction"]
    status = "完整预定窗口" if summary["complete"] else "阶段性窗口，剩余日期待回放"
    lines = [
        "# Experiment D · Dataset Diversity & Generalization", "",
        f"**覆盖至 {summary['observed_through']} · {status}**", "",
        f"已复现 D-E1 的 {reference['n_events']:,} 个事件预测、"
        f"{reference['n_requests']:,} 个合成请求与 {reference['n_recommendations']:,} 条策略推荐。", "",
    ]
    if summary["complete"] and "budget_comparison" in tables:
        lines.extend(main_findings(overview, risk, tables))
    lines.extend([
        "## 风险迁移", "",
        "GTFS 使用运营日前发布的最近版本。风险标签要求进站和出站均有严格匹配的 REAL 时间。"
        "实际发车减实际到站，再减最小换乘时间，小于零记为时间不足。"
        "M0 及其他基线沿用 V1 的训练样本与锁定参数。", "",
        "| 组别 | 运营日 | 计划事件 | 可标注 | 时间不足 | 有时间不足的天数 | 支持域内已标注 | M2b BSS | ΔBrier vs M0（95% 区间） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in overview.itertuples(index=False):
        interval = (f"[{format_value(row.brier_delta_vs_M0_ci_low, 6)}, "
                    f"{format_value(row.brier_delta_vs_M0_ci_high, 6)}]") if pd.notna(row.brier_delta_vs_M0_ci_low) else "—"
        skill = format_percent(row.brier_skill_score) if row.n_domain_shortfall else "—"
        lines.append(f"| {row.group} | {row.n_days} | {row.n_scheduled:,} | {row.n_labelled:,} | {row.n_insufficient_time} | "
                     f"{row.n_days_with_shortfall} | {row.n_domain_labelled:,} | {skill} | "
                     f"{format_value(row.brier_delta_vs_M0, 6)} {interval} |")
    lines.extend(["", "ΔBrier 为 M2b 减去 M0，负值表示误差较低。区间按运营日配对重采样。"
                  "D-E1 和 D-E3 共享已查看的参考日期。无正样本的分层保留样本数与 ΔBrier，"
                  "汇总表中的 BSS 与详细表中的 AP 留空。", "",
                  "### 新 OD 贡献的独有换乘", "",
                  "| 组别 | 共享计划事件 | OD 独有计划事件 | 独有时间不足 | 独有事件支持域内已标注 | 独有 M2b BSS |",
                  "|---|---:|---:|---:|---:|---:|"])
    for group in ("D-E3", "D-E4"):
        subsets = risk.loc[risk.group.eq(group) & risk.axis.eq("event_overlap") & risk.model.eq("M2b")].set_index("level")
        if subsets.empty:
            continue
        shared = int(subsets.loc["shared", "n_scheduled"]) if "shared" in subsets.index else 0
        if "od_only" in subsets.index:
            only = subsets.loc["od_only"]
            skill = format_percent(only.brier_skill_score) if only.n_domain_shortfall else "—"
            lines.append(f"| {group} | {shared:,} | {int(only.n_scheduled):,} | {int(only.n_insufficient_time)} | "
                         f"{int(only.n_domain_labelled):,} | {skill} |")
        else:
            lines.append(f"| {group} | {shared:,} | 0 | 0 | 0 | — |")
    lines.extend(["", "同一个换乘只在跨 OD 汇总中计一次。各 OD 的表保留各自事件范围。"
                  "站点、时段和日期分层见 [风险对照表](risk_model_comparison.csv)。", "",
                  "## 路线排序", "",
                  "| 组别 | Fuzzy 偏好 | Numeric λ | Fuzzy 多用分钟 | 预测风险差（百分点） | 配对时间可行性差（百分点） | 配对历史请求 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    if "budget_comparison" in tables:
        for row in tables["budget_comparison"].sort_values(["group", "fuzzy_extra_minutes"]).itertuples(index=False):
            lines.append(f"| {row.group} | {row.profile} | "
                         f"{format_value(row.numeric_reference_at_most_time_preference_lambda)} | "
                         f"{format_value(row.time_delta_minutes)} | {format_value(row.risk_delta_pp, 3)} | "
                         f"{format_value(row.timing_feasibility_delta_pp, 3)} | {row.n_paired_timing:,} |")
    lines.extend(["", "Numeric 取冻结 λ 网格中、在 Fuzzy 的平均时间上限内风险最低的点。"
                  "差值均为 Fuzzy 减 Numeric。历史可行性按双方都具有效换乘时间标签的请求配对计算。"
                  "取消和不停站另计。", "",
                  "### 两项锚点扰动", "",
                  "| 组别 | 扰动 | Top‑1 换选率 | 唯一换乘对 | 最常见的三种时刻组合占比 |",
                  "|---|---|---:|---:|---:|"])
    for row in tables["anchor_sensitivity"].sort_values(["group", "parameter"]).itertuples(index=False):
        anchor = "时间 5→7 分钟" if row.parameter.startswith("additional") else "风险 5%→4%"
        lines.append(f"| {row.group} | {anchor} | {format_percent(row.request_switch_rate)} | "
                     f"{row.n_unique_transfer_pairs} | {format_percent(row.top_3_timetable_pairs_share)} |")
    lines.extend(["", "请求网格描述合成出行机会。同日请求和共享车次存在依赖，"
                  "因此事件级结果与运营日级区间和请求级比例一起阅读。", "",
                  "## 输出", "",
                  "- [数据覆盖和运行清单](dataset_summary.json) · [分层样本审计](diversity_audit.csv)",
                  "- [跨日期比较](temporal_evaluation.csv) · [同日跨 OD 比较](spatial_evaluation.csv)",
                  "- [请求级比较](routing_model_comparison.csv) · [事件级比较](event_level_evaluation.csv) · [逐日结果](routing_daily.csv)",
                  "- [同时间上限比较和区间](budget_comparison.csv) · [锚点敏感性](anchor_sensitivity.csv) · [Crisp/Fuzzy 局部边界](boundary_smoothness.csv)",
                  "- [时间–风险图](figures/time_risk_by_od.png) · [分站校准图](figures/calibration_by_station.png) · "
                  "[逐日时间不足事件](figures/risk_distribution.png) · [换选图](figures/preference_sensitivity_by_od.png)",
                  "- [展示案例与筛选分母](representative_cases.md)", "",
                  "## 复跑命令", "", "```sh", "python -m src.generalization.download",
                  "python -m src.generalization.replay",
                  "python -m src.generalization.run_experiment --output results/dataset_generalization_rerun",
                  "```", "",
                  "下载入口补齐官方 GTFS 和 12 月逐日 IST。11 月 IST 月包放在 "
                  "`data/raw/gtfs/window_20261012_20261122/`，来源与逐日输入哈希见运行清单。", ""])
    (directory / "generalization_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_case_report(directory, cases, summary["case_thresholds"])
    write_figures(directory / "figures", tables)
