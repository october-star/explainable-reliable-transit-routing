# Numeric Route Scoring V1 · Biel/Bienne → Luzern

**可靠性优先相对最快路线平均增加 4.33 分钟，将 M2b 预测的换乘时间不足风险从 4.610% 降至 1.606%。** 从时间优先切换到可靠性优先时，**3,269 / 6,307 个请求（51.83%）**更换推荐路线。以下结果来自 2026-11-16 至 11-22 的同一批请求、候选和冻结概率。 [实验汇总](../results/numeric_scoring/evaluation_summary.json) · [模型对照结果](../results/numeric_scoring/model_comparison.csv)

## 1. 候选范围与时间口径

每个运营日用当天零点前已发布的最近官方 GTFS 复跑原铁路生成器。11-16 使用 `20261111`，11-17 至 11-19 使用 `20261114`，11-20 至 11-22 使用 `20261118`。研究范围限定为 Biel/Bienne → Luzern、在 Bern 或 Olten 一次换乘的铁路行程。计划行程时长上限为 180 分钟，同站换乘窗口上限为 60 分钟，采用明确适用的 GTFS type-2 最低换乘时间。 [GTFS 日期配置](../experiments/configs/historical_transfer_window_20261012_20261122.json) · [GTFS 时刻与运营日规范](https://gtfs.org/documentation/schedule/reference/#stop_timestxt)

沿用项目的主要请求网格，每天当地 06:00 到 21:00（含）每分钟一个请求。首车须在 `[请求时刻, 请求时刻 + 60 分钟)` 发车。总用时 T 为**目的地计划到达时刻减请求时刻**，因此含首车初始等待。7 天共 6,307 个请求、1,139 条不同 GTFS 路线和 64,685 条请求–路线候选记录。B0 的“最快”适用于上述共同候选范围。 [请求网格方法](../outputs/transfer_tradeoff_examples/20260917/method_zh.md) · [请求数据](../results/numeric_scoring/requests.parquet) · [候选数据](../results/numeric_scoring/candidate_routes.parquet)

冻结的 M2b 对每条计划路线只接收换乘站和计划换乘余量。生成候选、预测、Pareto 分析和排序完成后，再通过运营日、两端停站事件与最低换乘时间生成的换乘 ID 关联历史标签。1,139 条路线全部关联成功，并逐条校验了快照、车次、换乘站与计划时刻。Fuzzy 阶段可直接读取同一份候选数据，其中只含计划信息与冻结概率。 [M2b 风险模型](../results/risk_estimation/model_v1.json) · [冻结配置](../configs/numeric_model_v1.yaml)

## 2. 评分、基线与覆盖策略

- **B0（Fastest）**按总用时从小到大选取。**B1（Maximum Slack）**按计划换乘余量从大到小选取，余量相同时优先总用时更短的路线。
- **N1（Numeric）**最小化广义成本 `C(r) = T_r + λ × 100p_r`。`p_r` 为换乘时间不足概率，`100p_r` 的单位是风险百分点。计划余量通过 M2b 进入成本，成本本身是等效分钟。
- 时间优先、平衡、可靠性优先的 λ 分别为 **1、3、5 分钟／风险百分点**。这些值是预设实验场景。成本在 10⁻⁹ 分钟的容差内相同时，优先选择总用时更短者，最后以稳定路线 ID 断开平局。
- 计划余量小于 0 的候选排除。完整覆盖请求对所有合格路线计算 N1。部分覆盖请求只在有概率的候选中排序，并标记覆盖状态。全部缺概率时回退到 B0，广义成本留空。没有合格候选的请求单列。
- Pareto 支配使用同一请求中可打分路线的总用时和预测风险。两者均不大且至少一项更小才构成支配。Pareto 状态用于诊断，B0、B1 和 N1 使用同一候选集。

本实验的 64,685 个候选记录均有 M2b 概率，6,307 个请求全覆盖，部分覆盖和回退请求均为 0。N1 的经验回退覆盖率因无回退需求而留空。部分覆盖、全部缺概率、负余量排除和平局处理均通过专门测试。 [逐路线评分](../results/numeric_scoring/route_scores.parquet) · [Pareto 前沿示例](../results/numeric_scoring/figures/pareto_frontier.png)

## 3. A/B 案例和偏好敏感性

Route A 经 Bern，121 分钟，6 分钟余量，M2b 预测风险 **1.283323%**。Route B 经 Olten，125 分钟，28 分钟余量，风险 **0.109011%**。两者互不支配。以下成本从模型的完整精度概率计算。 [原始案例](../outputs/transfer_tradeoff_examples/20260917/slide_examples.md#example-2--earliest-departure-2026-09-17t0800000200) · [路线案例结果](../results/numeric_scoring/route_case_results.json)

| 偏好 | λ | A 广义成本 | B 广义成本 | 推荐 |
| --- | ---: | ---: | ---: | --- |
| 时间优先 | 1 | 122.283 | 125.109 | A |
| 平衡 | 3 | 124.850 | 125.327 | A |
| 可靠性优先 | 5 | 127.417 | 125.545 | B |

B 减少 **1.174312 个百分点**的预测风险，同时增加 4 分钟。推荐转换点为 **λ = 3.406250 分钟／风险百分点**。交点按时间优先规则选择 A，超过交点选择 B。完整测试网格对 0 至 10 之间每隔 0.25 的 λ 进行了敏感性检验。随着 λ 增加，每个请求的推荐风险都单调不增、总用时单调不减。 [A/B 交点图](../results/numeric_scoring/figures/preference_sensitivity.png) · [测试集时间–风险图](../results/numeric_scoring/figures/time_risk_tradeoff.png) · [41 个 λ 的结果](../results/numeric_scoring/sensitivity_analysis.csv)

## 4. 七个测试运营日的评价

| 策略 | 平均总用时（分） | 较 B0 增时（分） | 平均预测风险 | 较 B0 降低（百分点） | 各自有效标签可行率 | 共同有效标签可行率 | 取消 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 · 最快 | 104.00 | 0.00 | 4.610% | 0.000 | 94.96% | 95.36% | 12 |
| B1 · 最大余量 | 186.50 | +82.50 | 0.00039% | 4.610 | 100.00% | 100.00% | 85 |
| N1 · 时间优先 | 104.00 | 0.00 | 4.610% | 0.000 | 94.96% | 95.36% | 12 |
| N1 · 平衡 | 107.11 | +3.11 | 1.963% | 2.647 | 98.09% | 98.06% | 75 |
| N1 · 可靠性优先 | 108.33 | +4.33 | 1.606% | 3.005 | 98.44% | 98.42% | 73 |

各自有效标签的请求分母依次为 6,295、6,222、6,295、6,232、6,234。共同分母为五个策略所选换乘均有二元标签的 **6,147 个请求**。五种策略所选路线均无未知标签。取消单独计数，N1 的目标和历史可行率均聚焦换乘**时间是否足够**。平衡与可靠性优先在共同请求上的可行率分别比 B0 高约 2.70 和 3.06 个百分点，同时取消请求更少的策略是 B0 和时间优先。 [逐请求推荐与历史标签](../results/numeric_scoring/recommendations.parquet)

三个 N1 场景均为 0/6,307 次 Pareto 违反。时间优先与 B0 对所有请求均选了同一条路线。B0 的 317 次请求级时间不足对应 **13 个**不同的换乘事件，平衡与可靠性优先各对应 **5 个**。这些比例描述均匀请求网格下的时间不足与策略响应，同一列车事件可被多个请求引用。当前七日回放提供描述性证据，乘客偏好和解释可理解性需要额外用户研究。

## 5. 冻结接口和复跑

Fuzzy 可按 `request_id` 读取 [candidate_routes.parquet](../results/numeric_scoring/candidate_routes.parquet)，共用 `route_id`、`travel_time_minutes`、`predicted_risk`、`prediction_supported` 及 M2b 版本。需要历史评价时，以 `transfer_id` 关联历史 Parquet，在各方法完成选择之后回放。建议沿用这里的部分覆盖和最快回退规则。

从仓库根目录运行下列命令，使用历史数据阶段下载的三份 GTFS 快照及冻结版 M2b。默认路径为 `results/numeric_scoring/`，复跑可经 `--output` 指定新的结果目录。

```sh
python -m src.scoring.run_experiment --output results/numeric_scoring_rerun
python -m unittest discover -s tests
```

[Numeric V1 配置](../configs/numeric_model_v1.yaml) · [评分函数](../src/scoring/numeric_model.py) · [复跑入口](../src/scoring/run_experiment.py)
