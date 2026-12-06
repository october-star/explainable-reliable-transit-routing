"""Generate the Experiment C audit, offline questionnaire, and descriptive analysis."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.context.run_experiment import DEFAULT_CONFIG, settings
from src.risk.prepare_dataset import ROOT, sha256
from src.scoring.fuzzy.inference import Sugeno
from src.scoring.run_experiment import write_json

from .analysis import COLUMNS, LABELS, METRICS, OBJECTIVE_METRICS, plot_conditions, plot_fidelity, read_responses, summarize
from .audit import CHECKS, audit_archived, audit_stimulus, tally
from .questions import LIKERT, questions, versions
from .stimuli import CONDITIONS, RISK_NOTE, boundary_cases, risk_text, study_cases

SOURCE = Path(__file__).parent
DEFAULT_OUTPUT = ROOT / "results/explanation_evaluation"
ARCHIVE_FILES = {
    "candidates": "results/numeric_scoring/candidate_routes.parquet",
    "ab_case": "results/numeric_scoring/route_case_results.json",
    "scored": "results/fuzzy_scoring/route_scores.parquet",
    "traces": "results/fuzzy_scoring/rule_activations.parquet",
    "recommendations": "results/fuzzy_scoring/recommendations.parquet",
}
EXPECTED_CHOICES = {
    "C01": ("B", "scored"), "C02": ("A", "scored"), "C03": ("B", "scored"),
    "C04": ("A", "scored"), "C05": ("B", "scored"), "C06": ("A", "scored"),
    "missing_risk": ("A", "fastest_eligible_fallback"), "partial_risk": ("B", "scored"),
    "no_scheduled_route": (None, "no_scheduled_route"), "no_context_route": (None, "no_context_eligible_route"),
}
CHECK_LABELS = {
    "time_semantics": "时间语义", "risk_semantics": "风险语义", "preference": "偏好",
    "rule": "规则激活", "contribution": "评分重算", "ranking": "排名",
    "contrast": "对比差值", "uncertainty": "不确定性表达", "context": "个人情境",
    "fallback": "缺失风险与回退",
}


def build_questionnaire(cases, schedule, output):
    public = {}
    for case in cases:
        public[case["id"]] = {
            "recommendation": case["recommendation"],
            "source": ("Simulated passenger needs on archived journeys"
                       if case["context"] else "Archived journey comparison"),
            "passenger": case["passenger_brief"], "explanations": case["explanations"],
            "routes": [{"route": route["route"], "station": route["station"],
                        "travel": f'{route["travel_time_minutes"]:g}', "slack": f'{route["slack_minutes"]:g}',
                        "risk": risk_text(route["predicted_risk"])} for route in case["routes"]],
            "questions": {key: {"prompt": item["prompt"], "options": item["options"]}
                          for key, item in case["questions"].items()},
        }
    data = {"cases": public, "versions": schedule, "columns": COLUMNS, "likert": LIKERT, "risk_note": RISK_NOTE}
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    template = (SOURCE / "questionnaire.html").read_text(encoding="utf-8")
    (output / "questionnaire.html").write_text(template.replace("/* STUDY_DATA */ null", payload), encoding="utf-8")
    schedule_table = ["| Version | 1 | 2 | 3 | 4 | 5 | 6 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for version, rows in schedule.items():
        assignments = " | ".join(f"{row['case_id']} / {row['condition']}" for row in rows)
        schedule_table.append(f"| {version} | {assignments} |")
    guide = (SOURCE / "questionnaire.md").read_text(encoding="utf-8")
    (output / "questionnaire.md").write_text(guide.replace("{{SCHEDULE}}", "\n".join(schedule_table)), encoding="utf-8")


def audit_report(fidelity, cases, output):
    historic, study, boundary = (fidelity[key] for key in ("frozen_F1", "study_cases", "boundary_cases"))
    rows = []
    for key, label in CHECK_LABELS.items():
        counts = [section["checks"][key] for section in (historic, study, boundary)]
        line = " | ".join(f"{c['errors']:,} / {c['evaluated']:,}" if c["evaluated"] else "—" for c in counts)
        rows.append(f"| {label} | {line} |")
    example = cases[0]
    pair = example["contrast"]
    winner = next(r for r in example["routes"] if r["route"] == example["recommendation"])
    max_rule = max(pair["rule_contribution_deltas"], key=pair["rule_contribution_deltas"].get)
    words = fidelity["stimulus_word_counts"]
    table = "\n".join(rows)
    report = rf"""# Experiment C1 · 解释忠实度

历史冻结集的 {historic['all_applicable_checks_pass']:,} / {historic['rows']:,} 条 F1 推荐通过全部适用检查。六个问卷案例和四个边界案例也分别通过 {study['all_applicable_checks_pass']}/{study['rows']} 和 {boundary['all_applicable_checks_pass']}/{boundary['rows']}。下表为失败数／适用分母，破折号表示该检查不适用。

| 检查 | 冻结 F1 | 问卷案例 | 边界案例 |
| --- | ---: | ---: | ---: |
{table}

冻结审计读取既有评分和规则轨迹，按配置重算推荐及第二名的隶属度与激活强度，检查贡献重算、历史推荐与排名、实际第二名和成对差值。存档解释的不确定性检查针对措辞。问卷及边界案例还核查共享风险定义、个人最低余量、舒适目标、预算，以及无估计和无合格路线的说明。历史冻结集全部有 M2b 风险，回退只在边界案例中测试。

## 对比解释

每条有可评分备选的推荐以冻结第二名为对照。各规则的贡献差为推荐路线贡献减去备选路线贡献。F2 使用 \(1-α\) 加权的 F1 规则贡献差，再加 \(100α\) 乘舒适隶属度差。硬约束只留下一个合格路线时，解释给出约束原因，评分差为空。

冻结集有 {fidelity['paired_rows']:,} 个可评分对照，分差重算最大绝对误差为 {fidelity['max_margin_error']:.3g} 分。{fidelity['activation_differs_from_own_contribution']:,} 条推荐的最强激活规则与其最大评分贡献规则不同。{fidelity['positive_driver_differs_from_activation']:,} / {fidelity['pairs_with_positive_driver']:,} 个具有正贡献差的对照中，最大正贡献差规则与推荐路线的最强激活规则不同。

C01 可靠性优先时，B 比 A 多 {pair['travel_time_minutes']:g} 分钟，M2b 风险低 {abs(pair['risk_pp']):.3f} 个百分点（相对下降 {abs(pair['risk_relative_percent']):.1f}%），计划余量多 {pair['slack_minutes']:g} 分钟。B 的时间隶属度为 Short {winner['time_memberships']['Short']:.2f}、Moderate {winner['time_memberships']['Moderate']:.2f}，风险完全属于 Low。B 的 F1 评分为 {winner['score']:.3f}，领先 {pair['score_gap']:.3f} 分，分差的最大正贡献来自 {max_rule}。评分反映模型适宜度，M2b 预测的事件及适用范围由统一说明给出。

六个案例的解释文本词数范围为 E0 {words['E0']['min']}–{words['E0']['max']}、E1 {words['E1']['min']}–{words['E1']['max']}、E2 {words['E2']['min']}–{words['E2']['max']}。词数不含公共表格、推荐标签、乘客情境或风险说明。不同表达仍存在长度与信息组织差异。

[逐条审计](explanation_audit.csv) · [案例与边界证据](explanation_examples.json) · [错误类型图](figures/fidelity_errors.png)
"""
    (output / "explanation_fidelity_report.md").write_text(report, encoding="utf-8")


def human_report(summary, fidelity, output):
    heading = "| 指标 | E0 Numeric | E1 Natural language | E2 Fuzzy | E2 − E1 配对差 |"
    lines = [heading, "| --- | ---: | ---: | ---: | ---: |"]
    for metric in METRICS:
        paired = summary["paired_median_differences"]["E2_minus_E1"][metric]
        values = [summary["by_condition"][condition][metric] for condition in CONDITIONS] + [paired]
        formatting = []
        for i, valueset in enumerate(values):
            if valueset["n"] == 0:
                formatting.append("—")
                continue
            is_proportion = metric in (*OBJECTIVE_METRICS, "recommendation_agreement", "constraint_satisfaction")
            unit = " pp" if is_proportion and i == 3 else ""
            scale = 100 if unit else 1
            fmt = ".1%" if is_proportion and not unit else ".2f"
            middle, q1, q3 = (format(scale * valueset[key], fmt) for key in ("median", "q1", "q3"))
            formatting.append(f"{middle}{unit} [{q1}, {q3}], n={valueset['n']}")
        label = "Objective preference fit" if metric == "preference" else LABELS[metric]
        lines.append(f"| {label} | " + " | ".join(formatting) + " |")
    report = (SOURCE / "report.md").read_text(encoding="utf-8")
    report = report.replace("{{COMPLETE}}", str(summary["complete_participants"]))
    report = report.replace("{{RESPONSES}}", str(summary["response_rows_received"]))
    report = report.replace("{{INCOMPLETE}}", str(summary["excluded_incomplete_participants"]))
    for key, token in (("frozen_F1", "F1"), ("study_cases", "STUDY"), ("boundary_cases", "BOUNDARY")):
        count = fidelity[key]
        report = report.replace("{{" + token + "}}", f"{count['all_applicable_checks_pass']:,} / {count['rows']:,}")
    report = report.replace("{{TABLE}}", "\n".join(lines))
    (output / "linguistic_explanation_evaluation_report.md").write_text(report, encoding="utf-8")


def run(output, response_paths=None):
    config, numeric, fuzzy, profiles = settings(DEFAULT_CONFIG)
    files = {key: ROOT / filename for key, filename in ARCHIVE_FILES.items()}
    frozen_hashes = {filename: sha256(files[key]) for key, filename in ARCHIVE_FILES.items()}
    for key in ("candidates", "ab_case"):
        if frozen_hashes[ARCHIVE_FILES[key]] != fuzzy["numeric_sha256"][files[key].name]:
            raise ValueError(f"Frozen file differs from Fuzzy V1 configuration: {files[key]}")
    if frozen_hashes[ARCHIVE_FILES["recommendations"]] != config["fuzzy_baselines_sha256"]:
        raise ValueError("Frozen Fuzzy recommendations differ from the Experiment B baseline")
    candidates = pd.read_parquet(files["candidates"])
    original = json.loads(files["ab_case"].read_text(encoding="utf-8"))
    cases = study_cases(candidates, original, numeric, fuzzy, config, profiles)
    for i, case in enumerate(cases):
        case["questions"] = questions(case, i)
    schedule = versions(cases)
    boundaries = boundary_cases(original, numeric, fuzzy, config, profiles)
    archived = audit_archived(*(pd.read_parquet(files[key]) for key in ("scored", "traces", "recommendations")), fuzzy)
    model = Sugeno.from_config(fuzzy)
    study_rows, boundary_rows = [
        pd.DataFrame([audit_stimulus(case, model, fuzzy, EXPECTED_CHOICES[case["id"]]) for case in group])
        .assign(population=population)
        for group, population in ((cases, "study_cases"), (boundaries, "boundary_cases"))
    ]
    audit = pd.concat([frame.dropna(axis=1, how="all") for frame in (archived, study_rows, boundary_rows)],
                      ignore_index=True)
    audit["all_applicable_checks_pass"] = audit[list(CHECKS)].astype("boolean").fillna(True).all(axis=1)
    positive = archived.largest_positive_delta_rule.notna()
    word_counts = {condition: [len(case["explanations"][condition].split()) for case in cases]
                   for condition in CONDITIONS}
    fidelity = {
        "frozen_F1": tally(archived), "study_cases": tally(study_rows), "boundary_cases": tally(boundary_rows),
        "combined": tally(audit), "paired_rows": int(archived.alternate.notna().sum()),
        "max_margin_error": float(archived.margin_error.max()),
        "activation_differs_from_own_contribution": int(archived.strongest_rule.ne(archived.largest_own_contribution_rule).sum()),
        "pairs_with_positive_driver": int(positive.sum()),
        "positive_driver_differs_from_activation": int(archived.loc[positive, "strongest_rule"]
                                                       .ne(archived.loc[positive, "largest_positive_delta_rule"]).sum()),
        "stimulus_word_counts": {key: {"min": min(values), "max": max(values)} for key, values in word_counts.items()},
    }

    output.mkdir(parents=True, exist_ok=True)
    local_responses = output / "participant_responses.csv"
    if not local_responses.exists():
        local_responses.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    human = summarize(read_responses(response_paths or [local_responses], cases, schedule))
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plot_conditions(human, OBJECTIVE_METRICS, (-.03, 1.03), "Proportion correct · median and IQR",
                    figures / "objective_comprehension.png")
    plot_conditions(human, LIKERT, (.8, 5.2), "Rating · median and IQR", figures / "subjective_evaluation.png")
    plot_fidelity(fidelity["combined"], figures / "fidelity_errors.png")
    build_questionnaire(cases, schedule, output)
    audit.to_csv(output / "explanation_audit.csv", index=False)
    examples = [cases[0], cases[3], *boundaries]
    write_json(output / "explanation_examples.json", {"risk_definition": RISK_NOTE, "examples": examples})
    write_json(output / "explanation_evaluation_cases.json", {"risk_definition": RISK_NOTE, "versions": schedule,
                                                             "cases": cases, "frozen_input_sha256": frozen_hashes})
    write_json(output / "evaluation_summary.json", {"fidelity": fidelity, "human": human})
    audit_report(fidelity, cases, output)
    human_report(human, fidelity, output)
    if not audit.all_applicable_checks_pass.all():
        raise AssertionError(f"Experiment C fidelity failures are listed in {output / 'explanation_audit.csv'}")
    return fidelity, human


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--responses", type=Path, nargs="+", help="One or more questionnaire CSV exports")
    args = parser.parse_args()
    fidelity, human = run(args.output, args.responses)
    print(f"C1: {fidelity['combined']['all_applicable_checks_pass']:,} of {fidelity['combined']['rows']:,} audited rows passed.")
    print(f"C2/C3: {human['complete_participants']} complete participants. Results: {args.output}")


if __name__ == "__main__":
    main()
