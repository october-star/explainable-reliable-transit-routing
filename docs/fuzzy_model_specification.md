# Fuzzy Linguistic Preference Model V1

**冻结版本** `fuzzy-linguistic-preference-v1`  
**实验走廊** Biel/Bienne → Luzern，经 Bern 或 Olten 一次铁路换乘

Fuzzy V1 将计划旅行时间、M2b 预测的时间不足概率及可靠性偏好映射为 0–100 的路线适宜度。候选路线、计划换乘余量、历史标签和 M2b 参数沿用 Numeric V1。三组语言锚点和 27 个规则分数是方案预先指定的设计参数。运行时逐一验证冻结输入的 SHA-256，再对候选进行评分。[冻结配置](../configs/fuzzy_model_v1.yaml) · [统一对照实验](comparative_evaluation_report.md)

## 输入、隶属度和规则

| 输入 | 定义 | 由低到高的语言项 | 锚点 |
| --- | --- | --- | --- |
| 额外旅行时间 \(\Delta T\) | 路线旅行时间减去该请求所有合格候选的最短时间，旅行时间包含初始等待 | Short / Moderate / Long | 0 / 5 / 15 分钟 |
| 换乘风险 \(p\) | 冻结 M2b 对时间不足的概率估计，模糊化时使用 \(100p\) | Low / Medium / High | 0.5% / 2% / 5% |
| 可靠性偏好 \(u\) | 由用户指定的 0–1 强度，三个锚点同时作为预设场景 | Time-first / Balanced / Reliability-first | 0 / 0.5 / 1 |

对任一输入 \(x\) 及其锚点 \(a<b<c\)，左肩为 \(L(x)=\operatorname{clip}((b-x)/(b-a),0,1)\)，右肩为 \(H(x)=\operatorname{clip}((x-b)/(c-b),0,1)\)，中间三角为 \(M(x)=1-L(x)-H(x)\)。三个隶属度表示对相应语言类别的归属强度，总和为 1。风险概率是 M2b 的独立输入字段。[隶属函数图](../results/fuzzy_scoring/figures/membership_functions.png)

规则顺序为 `preference × additional time × risk`。矩阵的行依次是 Short、Moderate、Long，列依次是 Low、Medium、High。每个单元格都给出一个常数后件。

| 偏好 | Short | Moderate | Long |
| --- | --- | --- | --- |
| Time-first | 100 / 90 / 70 | 75 / 65 / 45 | 25 / 15 / 0 |
| Balanced | 100 / 75 / 35 | 85 / 60 / 25 | 45 / 25 / 0 |
| Reliability-first | 100 / 60 / 10 | 92 / 48 / 5 | 65 / 25 / 0 |

Type-1 零阶 Sugeno 使用 Product T-norm，规则强度为 \(w_{kij}=\mu_{P_k}(u)\mu_{T_i}(\Delta T)\mu_{R_j}(100p)\)。加权平均为 \(Q=\sum w_{kij}c_{kij}/\sum w_{kij}\)。单位和分割使分母恒为 1。该公式在每个锚点区间上沿单个轴作线性插值，跨区间连续。时间或风险升高时，各规则层的后件分数单调不增，因此固定其余输入时 \(Q\) 也单调不增。候选之间的最高分路线仍可能在分数曲线交点处切换。[原始 Takagi–Sugeno 论文](https://doi.org/10.1109/TSMC.1985.6313399) · [Sugeno 推理说明](https://www.mathworks.com/help/fuzzy/types-of-fuzzy-inference-systems.html) · [规则矩阵图](../results/fuzzy_scoring/figures/rule_matrices.png) · [评分曲面](../results/fuzzy_scoring/figures/suitability_surfaces.png)

## 排序、覆盖和解释

- `planned_slack_seconds >= 0` 的路线可参与排名。评分时采用其中具有冻结 M2b 概率的路线，缺失部分概率时标记 `partial`。额外旅行时间的参考值始终取全部合格候选中的最快时间。
- 合格候选的概率全部缺失时，按旅行时间和稳定 ID 回退到最快路线，标记 `none` 和 `fallback_used`，评分与规则轨迹为空。没有合格路线时标记 `no_candidates`，推荐为空。
- 分数按降序排列。与当前最高分相差不超过 `1e-9` 时，依次比较精确旅行时间、预测风险和稳定路线 ID。这一顺序也用于 F0。F0 在每个输入上取最大隶属度所属类别，类别并列时按表中从左到右的顺序取第一项，只触发一条规则。
- `rule_activations.parquet` 保存每个正激活的规则及其强度、后件、加权贡献。`recommendations.parquet` 的 F1 推荐行通过确定性模板说明实际时间、风险、适宜度和最强规则。强度并列时取最小规则 ID。规则 ID 从 `R01` 至 `R27`，偏好、时间、风险的三维顺序与配置一致。
- 每次实验独立从导出的规则贡献重建分数，再核对推荐、排名与模板引用的强度及后件。Pareto 对照只在有可用风险的合格候选之间检查旅行时间和预测风险。[评分与轨迹实现](../src/scoring/fuzzy/ranking.py)

## 真实 A/B 审计案例

沿用 Numeric V1 已核查的计划路线。A 经 Bern，121 分钟，预测时间不足风险为 1.283323%。B 经 Olten，125 分钟，风险为 0.109011%。两条路线分别增加 0、4 分钟。A 的风险隶属度为 Low 0.477785 与 Medium 0.522215，B 的时间隶属度为 Short 0.2 与 Moderate 0.8，且 Low 风险隶属度为 1。

| 偏好 | F1 分数 A | F1 分数 B | F1 推荐 | Numeric 推荐 |
| --- | ---: | ---: | --- | --- |
| Time-first | 94.778 | 80.000 | A | A |
| Balanced | 86.945 | 88.000 | B | A |
| Reliability-first | 79.111 | 93.600 | B | B |

Balanced 下，B 的 `R13` 以 0.8 强度贡献 68 分，`R10` 以 0.2 强度贡献 20 分。该模板解释对应 4 分钟额外时间、0.109% 预测风险和 88 分适宜度。B 的领先幅度约 1.055 分。完整重算结果保存了三个偏好的所有活跃规则和导致推荐改变的单项扰动。[A/B 计算与规则明细](../results/fuzzy_scoring/route_case_results.json)

## 复现与审计键

在仓库根目录运行以下命令。`--output` 指向新目录。流程先由指定版本的 GTFS 重建验证期候选并进行规则检查，再打开冻结的 Numeric 测试输入。对照所用的历史标签在全部选择和敏感性分析完成之后连接。

```bash
python -m src.scoring.fuzzy.run_experiment --output results/fuzzy_scoring_replay
python -m unittest discover -s tests
```

| 文件 | 粒度与用途 |
| --- | --- |
| `route_scores.parquet` | `request_id × route_id × preference_profile`，冻结候选的 F1 分数、输入隶属度、排名和是否推荐 |
| `rule_activations.parquet` | 每个评分键加 `rule_id`，只保存正激活规则，可求和还原分数 |
| `recommendations.parquet` | `request_id × policy`，保留 B0、B1、N1、F0、F1 的选择和历史标签，F1 含规则解释 |
| `sensitivity_analysis.csv` | 通过 `scope` 和 `experiment` 区分验证／测试及偏好、参数、边界和 Numeric λ 扫描 |
| `evaluation_summary.json` | 数据摘要、验证期 GTFS 版本、配置和冻结输入哈希、分数与解释审计 |

[结果文件](../results/fuzzy_scoring/) · [运行入口](../src/scoring/fuzzy/run_experiment.py)
