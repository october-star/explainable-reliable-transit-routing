# Biel/Bienne → Luzern 换乘权衡案例（2026-09-17）

本目录使用 `outputs/od_screening/20260917/` 的冻结结果。原 OD Screening 的 `scheduled_candidates.csv` 中 Biel/Bienne → Luzern 有 304 条计划一次换乘候选；未重新生成或按历史结果删减。`normalized_candidates.csv` 是供 `extract_transfer_tradeoffs.py` 直接读取的标准 CSV，每条候选一行，保留 GTFS 前后车 trip_id、四个停站事件键、两端停站 ID 和序号、换乘站、计划到发时刻、显式 type-2 规则的原始字段与源文件行号。`matched_visits.csv` 已由原筛选程序使用经过验证的严格 GTFS–IST 匹配生成；本次仅复用其可用 REAL 时刻及取消/不停标记。

筛选顺序是先从 304 条计划候选建立每分钟一个、60 分钟窗口的共同请求集合，按到达时间与计划换乘余量寻找非支配路线对，要求 A 严格早于 B 到达且 A 的计划余量严格小于 B；代表性案例的排序也只看计划字段。最后才对选定案例附上历史 REAL-only 回放标签。标准 CSV 中为审计目的同时保存每条候选的历史字段及验证标签，但这些字段不参与候选、Pareto 前沿或代表性案例的选择。

核对：原 OD Screening 的 Biel/Bienne 候选数为 304，主请求数为 901，结构性权衡请求为 901；本次更具体的“到达时间对计划余量”权衡也覆盖 901 个请求，得到 8,382 次请求内配对、503 组不同路线对。两个“901”的定义不同，在该运营日数值恰好相同。标准 CSV 中 304 条候选的历史回放为：时间满足 270、取消 24、时间不足 5、未知 5。历史时间不足只表示当日 REAL 事件间隔小于 GTFS 最小换乘时间，不表示确认有乘客误车。三个展示案例均为时间满足；选择过程没有按标签挑选案例，也没有估计风险概率。数据只涵盖该运营日与当前限定的铁路、显式 type-2 一次换乘规则，不能推断跨日表现。

`representative_pairs.csv` 和 `slide_examples.md` 含最多 3 组真实路线案例；`request_summary.csv` 与 `all_planned_tradeoff_pairs.csv` 保留逐请求计划筛选结果，`summary.json` 保留计数。原 OD Screening 的报告和输出未改动；测试还按其 manifest 中的 SHA-256 核对原报告与候选 CSV。

复现命令（项目根目录）：

```bash
/opt/anaconda3/bin/python3 -m src.evaluation.export_od_screening_tradeoffs
/opt/anaconda3/bin/python3 src/evaluation/extract_transfer_tradeoffs.py --candidates outputs/transfer_tradeoff_examples/20260917/normalized_candidates.csv --out outputs/transfer_tradeoff_examples/20260917
/opt/anaconda3/bin/python3 -m unittest discover -s tests -p test_od_screening_tradeoffs.py -v
```
