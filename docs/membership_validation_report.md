# 成员 A 实验总结：Fuzzy V1 隶属函数锚点验证

**结论：保留 Fuzzy V1 为默认配置，优先验证 T3 时间锚点 `0 / 10 / 45 min`，风险锚点暂保留 `0.5 / 2 / 5%`。** T3 保留了更多时间–风险差异，但改变了「时间优先」的行为；本实验没有证明它更符合乘客偏好或带来更高的实际换乘成功率。

## 1. 研究问题与方法

验证预设的时间与风险锚点能否区分现有候选路线，以及更换锚点是否改变同一请求的首选路线。分析使用 **2026 年 11 月 16–22 日**的冻结候选池：Biel/Bienne → Luzern、经 Bern 或 Olten 一次换乘，共 **6,307 个请求、64,685 条合格请求–路线记录**，M2b 预测覆盖率 **100%**。同一路线可出现在不同请求中，因此记录数不等于独立路线数。

- **时间输入**：候选的计划总耗时（含换乘等待）减去同一请求中最快合格候选的耗时。比较不同候选子集时不重算基准。
- **风险输入**：冻结 M2b 估计的换乘时间不足概率，不是误车率，也不包含取消。64,685 条记录对应 1,139 个路线 ID，但只有 13 种「换乘站＋计划换乘余量」组合和 13 个不同预测值。
- **实验控制**：固定候选、M2b、Fuzzy 规则、偏好档位和排序规则，只替换时间或风险锚点。模型未重训，默认 YAML 未修改。
- **区分能力口径**：在每个请求内，先找不被其他候选在计划耗时和预测风险上支配的 Pareto 点，再合并相同时间–风险组合。若两个不同点映射为同一隶属向量，则记为碰撞。碰撞是表示层指标，不等于推荐错误；Top-1 另用完整候选池比较。

## 2. A1–A3：数据分布与数学一致性

| 输入 | V1 锚点 | 中位数 / P95 | 下肩完全饱和 | 上肩完全饱和 |
| --- | --- | --- | ---: | ---: |
| 额外旅行时间 | 0 / 5 / 15 min | 50 / 85 min | 9.75%（0 min） | 70.68%（≥15 min） |
| M2b 预测风险 | 0.5 / 2 / 5% | 0.109% / 5.947% | 69.24%（≤0.5%） | 9.75%（≥5%） |

两组隶属函数均通过取值范围、归一化、覆盖、锚点、锚点附近连续性与边界检查。数学行为符合定义；问题在于当前锚点把多少实际候选映射成相同类别。筛到请求内 Pareto 前沿后，仍有 **62.59%** 的点在时间上完全为 `Long`；这一差异来自 Pareto 筛选，本批按时间–风险点去重没有进一步减少记录。

[分位数、区间与平均隶属度](../results/membership_validation/membership_distribution.md) · [时间分布图](../results/membership_validation/time_distribution.png) · [风险分布图](../results/membership_validation/risk_distribution.png)

## 3. A4：锚点敏感性与联合碰撞

时间实验比较 V1 与 T1–T4；风险实验比较 V1 与 R1–R4。T3 将时间上锚点从 15 提至 45 分钟、中锚点从 5 提至 10 分钟。R1 只将风险下锚点从 0.5% 降至 0.1%；风险碰撞请求比例仍是 100%，但受影响请求的平均碰撞跨度从 **0.1049** 缩到 **0.0082 个百分点**。更细地区分极小概率是否有实际价值，还要结合预测校准与乘客取舍判断。

| 联合配置 | 有联合碰撞的请求 | 参与碰撞的 Pareto 点 |
| --- | ---: | ---: |
| V1 时间 + V1 风险 | 100.00% | 62.59% |
| 只改时间 T3 | 49.83% | 33.14% |
| 只改风险 R1 | 100.00% | 53.04% |
| T3 + R1 | 49.83% | 33.14% |

在这四组里，联合碰撞的主要下降来自时间锚点。加上 R1 后碰撞指标没有再下降，但仍可能改变分数和排名。

[时间锚点实验](../results/time_anchor_sensitivity/time_anchor_sensitivity.md) · [风险锚点实验](../results/risk_anchor_validation/risk_anchor_sensitivity.md) · [联合锚点实验](../results/joint_anchor_sensitivity/joint_anchor_sensitivity.md)

## 4. 推荐层验证

以下变化相对于同一偏好档的原始 V1，均值以全部可配对请求为分母。负风险差表示冻结 M2b 的预测值降低，不代表实际失败率降低。

| 配置与偏好 | Top-1 换选率 | 平均计划耗时变化 | 平均预测风险变化 |
| --- | ---: | ---: | ---: |
| T3 · 时间优先 | 51.83% | +3.11 min | −2.65 个百分点 |
| T3 · 平衡 | 68.65% | +10.76 min | −1.71 个百分点 |
| T3 · 可靠性优先 | 6.26% | +0.25 min | −0.03 个百分点 |
| R1 · 可靠性优先 | 44.44% | +9.80 min | −0.08 个百分点 |

四组配置在三个偏好档均没有选出 Pareto 被支配路线。在 V1 和 T3 中，逐请求提高可靠性偏好时，两个相邻档位间均没有出现推荐风险上升。不过，**时间优先选到最快路线的比例从 V1 的 100% 降到 T3 的 48.17%**。如果「时间优先」承诺一定最快，T3 不能直接替代 V1；如果允许多花几分钟换取更低风险，团队要先明确可接受的时间代价。

[完整 Top-1 对照](../results/anchor_recommendation_sensitivity/top1_anchor_sensitivity.md) · [偏好一致性与逐请求结果](../results/anchor_preference_consistency/preference_consistency.md)

## 5. 结论、限制和交接

| 对象 | 当前决定 | 依据 |
| --- | --- | --- |
| 时间锚点 | T3 作为修订候选，暂不替换 V1 | 减少了联合碰撞，但改变了时间优先的行为。 |
| 风险锚点 | 暂保留 V1；R1 作为对照 | R1 缩小碰撞跨度，但与 T3 组合未进一步降低碰撞指标；单独使用时可靠性优先档的平均时间代价较高。 |
| 新版上线或性能结论 | 暂不下结论 | 本轮使用冻结测试候选做探索；不能用同一批数据确认选出的新锚点可泛化。 |

成员 A 的数据驱动验证已具备交付条件，**无需新增数据或重训 M2b**。若要正式采用新锚点，先明确偏好含义，再在**未参与锚点选择的独立日期**复核推荐表现。若要声称新锚点符合乘客对「短／中／长」或「低／中／高」的理解，还需要独立的乘客语义证据。这些问题不能靠直方图、碰撞率或预测风险变化单独回答。

## 6. 复现

从仓库根目录使用安装了 `requirements.txt` 的 Python 环境运行。脚本校验冻结候选与请求文件的哈希；`--output` 须指向**尚不存在**的目录，不覆盖现有结果。

```sh
python -m experiments.membership_validation.validate_membership --output results/rerun_membership
python -m experiments.membership_validation.time_anchor_sensitivity --output results/rerun_time
python -m experiments.membership_validation.risk_anchor_sensitivity --output results/rerun_risk
python -m experiments.membership_validation.joint_anchor_sensitivity --output results/rerun_joint
python -m experiments.membership_validation.anchor_recommendation_sensitivity --output results/rerun_top1
python -m experiments.membership_validation.anchor_preference_consistency --output results/rerun_preference
python -m unittest discover -s tests -p test_membership_validation.py
```
