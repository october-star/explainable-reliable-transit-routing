# Biel/Bienne → Luzern 换乘时间不足风险估计 V1

**验证集选出 M2b（计划换乘余量 + 换乘站的 Logistic Regression，C = 1）。** 在共同测试集的 1,124 条可标注换乘中，M2b 的 Brier Score 为 **0.011762**，M0 为 0.012309，Brier Skill Score 为 **+4.44%**。按运营日重采样的描述性 95% 区间为 +1.23% 至 +5.90%。测试集共 7 天，14 条时间不足分布于 5 天，其中 Bern 仅 1 条。该结果支持使用 M2b 作为本轮 Numeric 和 Fuzzy 对照的共同概率来源，分站校准和 M2b 与 M3b 的细微差异仍需更多运营日验证。 [模型对照表](../results/risk_estimation/model_comparison.csv) · [冻结模型](../results/risk_estimation/model_v1.json)

## 1. 数据冻结与时间划分

使用 2026-10-12 至 2026-11-22 的 42 个运营日，范围为 Biel/Bienne → Luzern 经 Bern 或 Olten 一次换乘。数据文件 SHA-256 为 `e405a189ed07768916e79b73fcf8281ad7aff7e6d6e5c6d98f46fab64a58efef`，运行时核对哈希、走廊、唯一换乘 ID、标签数量和日期切分。 [输入 Parquet](../data/processed/historical_transfers_20261012_20261122.parquet) · [冻结配置](../configs/risk_model_v1.yaml)

| 划分 | 运营日 | 天数 | 计划候选 | 可标注 | 时间不足 | 取消 | 未知 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 10-12 至 11-08 | 28 | 5,565 | 5,265 | 81 | 94 | 206 |
| 验证 | 11-09 至 11-15 | 7 | 1,139 | 1,002 | 23 | 8 | 129 |
| 测试 | 11-16 至 11-22 | 7 | 1,139 | 1,124 | 14 | 14 | 1 |
| **总计** | | **42** | **7,843** | **7,391** | **118** | **116** | **336** |

7,273 条 `feasible` 赋值 0，118 条 `insufficient_time` 赋值 1。两类标签均要求换乘端严格匹配、两端为可用 `REAL` 观测，且实际余量为零时算可行。取消和未知保留用于覆盖统计。模型估计的是在满足严格观测条件且列车未取消时的换乘时间不足概率。 [划分统计](../results/risk_estimation/split_summary.csv) · [训练集](../results/risk_estimation/splits/train.parquet) · [验证集](../results/risk_estimation/splits/validation.parquet) · [测试集](../results/risk_estimation/splits/test.parquet)

推理只读取计划换乘余量和换乘站。实际到发延误用于重算标签、分析训练样本和拟合 M3 的历史分布。验证集用于选定各变体参数和主模型，模型参数始终来自训练集。测试集用于最终评价。此前的数据分析已查看过全窗口的汇总分布，因此本次属于初步时间留出评估。验证集的未知结果多于测试集，评分反映每段日期内能获得严格标签的候选。

## 2. 净换乘延误

对每条可标注样本，在同一运营日时间轴上分别计算实际到站减计划到站的延误与实际发车减计划发车的延误。净换乘延误为两者之差，即 `L = δ_arrival − δ_departure`，实际余量为 `S_actual = S_planned − L`。7,391 条记录的重算结果均与原余量和标签一致。两端延误始终按原换乘配对，M3 使用严格尾概率 `P(L > S_planned)`。

| 训练换乘站 | 配对数 | 时间不足 | 净延误中位数 | 净延误 P95 | 到发延误 Pearson 相关系数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bern | 1,843 | 5 | −56 s | 86.9 s | 0.332 |
| Olten | 3,422 | 76 | −13 s | 266.0 s | 0.076 |

训练样本中，Olten 的净延误上尾更长。其 0–5 分钟计划余量组的净延误 P95 为 184.2 秒（758 条），5–10 分钟组为 299.8 秒（412 条）。组内车次构成和服务条件可能不同，说明 M3b 按站合并不同计划余量时仍要验证分布的可迁移性。 [净延误分布和 ECDF](../results/risk_estimation/figures/net_delay_distribution.png) · [按站和余量分组统计](../results/risk_estimation/dataset_summary.json)

## 3. 模型选择与测试

| 变体 | 训练估计 | 验证集选定配置 |
| --- | --- | --- |
| M0 | 全局失败率 | 81/5,265 = 1.5385% |
| M1 | 按余量分箱，以 M0 为先验均值做 Beta-Binomial 平滑 | 0、5、10、20、30 分钟为箱起点，先验强度 5 |
| M2a | 计划余量 Logistic Regression | L2 正则，C = 0.1 |
| M2b | 计划余量和换乘站 Logistic Regression | L2 正则，C = 1 |
| M3a | 合并两站训练配对延误的 ECDF | 严格上尾 |
| M3b | 分站估计训练配对延误的 ECDF | 严格上尾 |

M1 比较两套预设分箱和四种先验强度。M2 各变体比较四个 C 值，余量按训练集均值和标准差缩放，Olten 指示量保持 0/1。训练采用原始类别比例。主选准则为验证 Brier Score，平局依次比较验证 Log Loss 和冻结候选顺序。 [验证集参数搜索](../results/risk_estimation/validation_tuning.csv) · [六个变体的风险曲线](../results/risk_estimation/figures/risk_curves.png)

| 变体 | 验证 Brier ↓ | 测试 Brier ↓ | 测试 BSS ↑ | 测试 Log Loss ↓ | 测试 PR-AUC（AP）↑ | 测试计划／标注预测覆盖 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | 0.022484 | 0.012309 | 0.00% | 0.067305 | 0.012456 | 100%／100% |
| M1 | 0.021861 | 0.011822 | +3.95% | 0.050878 | 0.058834 | 100%／100% |
| M2a | 0.021870 | 0.011915 | +3.20% | 0.053351 | 0.058727 | 100%／100% |
| **M2b** | **0.021643** | **0.011762** | **+4.44%** | **0.049533** | **0.064639** | **100%／100%** |
| M3a | 0.022099 | 0.011918 | +3.18% | 0.052312 | 0.058727 | 100%／100% |
| M3b | 0.021906 | 0.011815 | +4.01% | 0.050584 | 0.064639 | 100%／100% |

六个变体都覆盖测试段 1,139 条计划候选和其中全部 1,124 条可标注样本，验证段也达到两种口径的 100%。测试标签可用率为 1,124/1,139（98.68%）。Log Loss 用 `[10⁻⁶, 1 − 10⁻⁶]` 做数值裁剪，Brier、AP 和输出概率保留原值。PR-AUC 采用 Average Precision 口径。以共同的 7 个测试运营日进行 1,000 次配对 bootstrap，随机种子为 42，每次保留抽中日期内的所有样本。 [逐条测试预测](../results/risk_estimation/test_predictions.parquet) · [指标与区间图](../results/risk_estimation/figures/model_comparison.png) · [AP 定义](https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.average_precision_score.html)

加入车站后，M2b 相比 M2a 的测试 Brier 差为 −0.000152，配对 95% 区间约为 [−0.000322, −0.000016]。M3b 分站后也改善了验证和测试的点估计。M2b 相比 M3b 的测试 Brier 差为 −0.000053，配对区间约为 [−0.000195, +0.000078]，说明当前测试窗口仍有两者排序反转的余地。

### 校准

校准使用固定的 0%、0.5%、1.5%、3%、100% 边界，图中仅标出有样本的概率组。M2b 的总体平均预测概率为 1.12%，共同测试集的观测率为 1.25%。 [全变体分组数据](../results/risk_estimation/calibration.csv) · [校准图](../results/risk_estimation/figures/calibration_plot.png) · [校准曲线定义](https://scikit-learn.org/1.5/modules/calibration.html)

| M2b 预测概率组 | 样本 | 时间不足 | 平均预测 | 观测率 |
| --- | ---: | ---: | ---: | ---: |
| 0–0.5% | 773 | 0 | 0.045% | 0.00% |
| 0.5–1.5% | 128 | 1 | 1.195% | 0.78% |
| 1.5–3% | 0 | 0 | — | — |
| 3–100% | 223 | 13 | 4.812% | 5.83% |

测试段较高风险组的观测频率比平均预测高 1.02 个百分点。由于发生事件的测试日仅有 5 天，分组频率用于描述本窗口的误差。

## 4. 路线案例与统一接口

使用 9 月 17 日项目案例的计划信息做接口演示。可靠性字段等于一减时间不足概率，适用于同一换乘时间风险口径。 [路线案例来源](../outputs/transfer_tradeoff_examples/20260917/slide_examples.md#example-2--earliest-departure-2026-09-17t0800000200) · [案例预测 JSON](../results/risk_estimation/route_case_predictions.json)

| 路线 | 换乘站 | 从请求时刻起总用时 | 计划余量 | M2b 时间不足风险 | 时间可行概率 |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Bern | 121 分钟 | 6 分钟 | 1.283% | 98.717% |
| B | Olten | 125 分钟 | 28 分钟 | 0.109% | 99.891% |

Numeric 和 Fuzzy 可对同一候选读取同一个冻结模型和预测接口。

```python
from src.risk.predict import predict_transfer_risk

prediction = predict_transfer_risk(scheduled_slack_seconds=360, transfer_station="Bern")
```

接口返回 `predicted_risk`、`predicted_reliability`、`prediction_supported`、`fallback_used` 和模型版本。支持范围为训练集中各站有标签的余量范围，Bern 为 360–3,240 秒，Olten 为 60–3,060 秒。范围外或其他站返回空概率。M1 的空训练分箱如适用可使用其全局先验并标记回退。本次入选 M2b，测试及两条路线案例均直接计算概率。训练范围内的预测仍需结合候选稀疏程度解释。

## 5. 复跑与核查

从仓库根目录用 Python 3.11 或更新版本运行。

```sh
python -m pip install -r requirements.txt
python -m src.risk.run_experiment --output results/risk_estimation_rerun
python -m src.risk.predict --scheduled-slack-seconds 360 --transfer-station Bern
```

完整重跑得到相同的预测表和 CSV／JSON 结果。核查了时间划分无交叠、净延误等于余量时的严格阈值、预测对事后列变动的独立性、接口和案例输出的一致性，并独立重算测试 Brier Score、Log Loss 和 AP。现有 39 项项目测试通过。 [实验入口](../src/risk/run_experiment.py) · [输入、版本及训练诊断](../results/risk_estimation/dataset_summary.json)
