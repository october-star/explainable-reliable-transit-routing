"""Schedule-only decision opportunity audit; no risk fitting or IST outcomes.

Requires Python >=3.9. Run from the project root:
    python3 src/evaluation/decision_opportunity.py
Grid queries use a shared request time ten minutes before earliest departure.
Boundary representatives cover all candidate-set changes at integer seconds.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
PLANNED_FIELDS = ('kind', 'origin', 'destination', 'departure', 'arrival',
                  'duration_seconds', 'first_trip_id', 'second_trip_id')


def seconds(value):
    h, m, s = map(int, value.split(':'))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError('Invalid schedule time: ' + value)
    return 3600 * h + 60 * m + s


def clock(value):
    return '%02d:%02d:%02d' % (value // 3600, value // 60 % 60, value % 60)


def load_routes(path):
    routes, seen = [], set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(PLANNED_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError('Missing planned candidate fields')
        for source in reader:
            # Deliberately discard all retrospective observation/outcome fields.
            row = {k: source[k] for k in PLANNED_FIELDS}
            if row['kind'] not in ('direct', 'one_transfer'):
                raise ValueError('Only direct and one-transfer candidates are supported')
            row['dep'] = seconds(row['departure'])
            row['arr'] = seconds(row['arrival'])
            row['transfers'] = int(row['kind'] == 'one_transfer')
            if row['arr'] <= row['dep'] or row['arr'] - row['dep'] != int(row['duration_seconds']):
                raise ValueError('Invalid planned candidate chronology/duration')
            key = (row['first_trip_id'], row['second_trip_id'], row['dep'], row['arr'])
            if key in seen:
                raise ValueError('Duplicate planned candidate')
            seen.add(key)
            row['candidate_id'] = '|'.join(map(str, key))
            routes.append(row)
    if not routes or {(r['origin'], r['destination']) for r in routes} != {('Bern', 'Zürich HB')}:
        raise ValueError('Expected nonempty Bern to Zürich HB candidates')
    return routes


def rank(route):
    return (route['arr'], route['transfers'], route['dep'], route['candidate_id'])


def analyze_request(routes, earliest, window, day, mode):
    pool = [r for r in routes if earliest <= r['dep'] < earliest + window]
    direct = sorted((r for r in pool if r['kind'] == 'direct'), key=rank)
    transfer = sorted((r for r in pool if r['kind'] == 'one_transfer'), key=rank)
    all_ranked = sorted(pool, key=rank)
    dt = datetime.strptime(day, '%Y%m%d').replace(tzinfo=ZoneInfo('Europe/Zurich'))
    out = {'request_id': '%s-W%d-%s' % (day, window // 60, clock(earliest)),
           'mode': mode, 'as_of_time': (dt + timedelta(seconds=earliest - 600)).isoformat(),
           'earliest_departure': clock(earliest), 'window_minutes': window // 60,
           'window_end_exclusive': clock(earliest + window),
           'candidate_count': len(pool), 'direct_count': len(direct), 'transfer_count': len(transfer),
           'baseline_kind': all_ranked[0]['kind'] if pool else '',
           'comparison': 'no_candidates', 'direct_minus_transfer_seconds': '',
           'risk_penalty_can_change_direct_choice': False}
    for name, group in [('direct', direct), ('transfer', transfer)]:
        best = group[0] if group else None
        for field in ('candidate_id', 'departure', 'arrival'):
            out['best_' + name + '_' + field] = best[field] if best else ''
        out['best_' + name + '_elapsed_seconds'] = best['arr'] - earliest if best else ''
        out['best_' + name + '_wait_seconds'] = best['dep'] - earliest if best else ''
        out['best_' + name + '_ride_seconds'] = best['arr'] - best['dep'] if best else ''
    if direct and transfer:
        gap = direct[0]['arr'] - transfer[0]['arr']
        out['direct_minus_transfer_seconds'] = gap
        out['comparison'] = 'transfer_faster' if gap > 0 else 'direct_faster' if gap < 0 else 'arrival_tie'
        out['risk_penalty_can_change_direct_choice'] = gap > 0
    elif direct:
        out['comparison'] = 'direct_only'
    elif transfer:
        out['comparison'] = 'transfer_only'
    for weight in (10, 30, 60):
        gap = out['direct_minus_transfer_seconds']
        # A symbolic threshold for this fastest-transfer / fastest-direct pair,
        # never an estimated probability. Values >1 cannot switch at this weight.
        out['pair_break_even_p_lambda_%d' % weight] = gap / (weight * 60) if gap != '' and gap > 0 else ''
    return out


def boundary_times(routes, start, end, window):
    """All constant-membership states for integer-second earliest departures.

    Membership dep >= t changes just after dep; dep < t+W changes just after
    dep-W. Check each boundary and its next second, plus the domain endpoints.
    Within a state all elapsed times shift equally, so ordering cannot change.
    """
    result = {start, end}
    for r in routes:
        for t in (r['dep'], r['dep'] + 1, r['dep'] - window, r['dep'] - window + 1):
            if start <= t <= end:
                result.add(t)
    return sorted(result)


def summarize(rows):
    comparison = Counter(r['comparison'] for r in rows)
    both = sum(comparison[k] for k in ('transfer_faster', 'direct_faster', 'arrival_tie'))
    positive = [r['direct_minus_transfer_seconds'] for r in rows if r['comparison'] == 'transfer_faster']
    return {'requests': len(rows), 'nonempty_requests': sum(r['candidate_count'] > 0 for r in rows),
            'both_options': both, 'comparison_counts': dict(comparison),
            'time_risk_opportunities': comparison['transfer_faster'],
            'baseline_uses_transfer': sum(r['baseline_kind'] == 'one_transfer' for r in rows),
            'possible_pair_switches_by_weight_minutes': {
                str(w): sum(gap <= w * 60 for gap in positive) for w in (10, 30, 60)}}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(source, output, day, windows=(30, 60, 90), step=60):
    routes = load_routes(source)
    if step <= 0 or not windows or any(w <= 0 or w > 960 for w in windows):
        raise ValueError('Invalid grid step or window')
    if any(not 21600 <= r['dep'] < 79200 for r in routes):
        raise ValueError('Source candidates extend outside the documented 06:00–22:00 departure scope')
    source_summary = source.with_name('summary.json')
    if source_summary.is_file() and json.loads(source_summary.read_text())['service_date'] != day:
        raise ValueError('Source operating date disagrees with the requested date')
    grid, boundaries, scenarios = [], [], []
    for minutes in windows:
        window, start, end = minutes * 60, 21600, 79200 - minutes * 60
        regular = [analyze_request(routes, t, window, day, 'one_minute_grid' if step == 60 else 'regular_grid')
                   for t in range(start, end + 1, step)]
        exact = [analyze_request(routes, t, window, day, 'boundary_state')
                 for t in boundary_times(routes, start, end, window)]
        grid.extend(regular)
        boundaries.extend(exact)
        scenarios.append({'window_minutes': minutes, 'earliest_start': clock(start),
                          'earliest_end_inclusive': clock(end),
                          'regular_grid': summarize(regular), 'boundary_states': summarize(exact)})
    summary = {'analysis_version': 'decision-opportunity-v1', 'operating_date': day,
               'source': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'candidate_count': len(routes), 'candidate_kinds': dict(Counter(r['kind'] for r in routes)),
               'planned_fields_used': list(PLANNED_FIELDS), 'historical_outcome_fields_used': [],
               'prediction_policy': 'Shared request t0 = earliest departure minus 10 minutes.',
               'time_objective': 'Scheduled destination arrival minus request earliest departure; includes origin waiting.',
               'tie_break': 'Earliest arrival, fewer transfers, earlier departure, stable candidate ID.',
               'grid_step_seconds': step,
               'evaluation_mode': 'retrospective_schedule_based',
               'scope': 'Only the supplied previously generated planned candidates; direct or explicit type-2 transfer at Olten. No current-day IST outcomes used; not all network routes or actual passenger requests.',
               'scenarios': scenarios}
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'request_grid.csv', grid)
    write_csv(output / 'boundary_requests.csv', boundaries)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    lines = ['# Decision Opportunity Analysis v1 — 结果报告', '',
             '运营日：%s。输入：既有的 %d 条 Bern→Zürich HB 计划候选（%d 条直达、%d 条经 Olten 换乘）。' % (
                 datetime.strptime(day, '%Y%m%d').date().isoformat(), len(routes),
                 sum(r['kind'] == 'direct' for r in routes), sum(r['kind'] == 'one_transfer' for r in routes)), '',
             '## 方法与口径', '',
             '- 每个请求统一 t0＝最早出发时间前 10 分钟；窗口采用左闭右开区间。',
             '- 基线最小化“计划到达时间−请求最早出发时间”，包含起点等车时间。到达相同时优先少换乘，再优先较早出发和稳定标识。',
             '- 不使用取消、历史延误或历史结果筛选候选，不训练概率模型。只使用 summary.json 中列明的计划字段。',
             '- 主场景为 60 分钟搜索窗口；30、90 分钟作为窗口敏感性分析。每种窗口只纳入完整落在既有 06:00–22:00 出发范围内的请求，因此分母不同。',
             '- 一分钟请求网格用于可复核的场景计数；边界检查覆盖整数秒精度下所有候选集合变化。后者检查 dep、dep+1、dep−W、dep−W+1 及域端点；同一集合状态中所有候选的总耗时均减去相同的 t，因此相对排序不变。',
             '- 所有请求均为合成请求，不能解释为实际乘客需求占比。网格和边界代表点均不构成独立统计样本。', '',
             '## 实测结果', '',
             '| 窗口 | 最早出发范围（含端点） | 网格请求数 | 同时有直达与换乘 | 换乘更早到达 | 边界代表点 | 边界中的权衡机会 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for s in scenarios:
        g, b = s['regular_grid'], s['boundary_states']
        lines.append('| %d 分钟 | %s–%s | %d | %d | %d | %d | %d |' % (
            s['window_minutes'], s['earliest_start'], s['earliest_end_inclusive'],
            g['requests'], g['both_options'], g['time_risk_opportunities'], b['requests'], b['time_risk_opportunities']))
    all_covered = all(s['boundary_states']['both_options'] == s['boundary_states']['requests'] and
                      s['boundary_states']['time_risk_opportunities'] == 0 for s in scenarios)
    lines.extend(['', '## 结论与解释', ''])
    if all_covered:
        lines.extend(['**所有检查的请求状态都同时存在直达与换乘，但最快直达均不晚于最快换乘。时间—换乘风险权衡机会为 0。**', '',
                      '对每个请求，存在直达路线 d 满足 T(d)≤T(r)，其中 r 为任意换乘候选。当前模型赋予直达的换乘风险惩罚为 0，且 λ≥0、预测风险≥0，因此 C(d)=T(d)≤T(r)+λp(r)。在规定的平局规则下，风险惩罚无法将最优选择从直达改为换乘。该判断不需要假定任何具体风险概率。', '',
                      '因此，10、30、60 分钟的示例偏好权重都没有改变最优选择的空间；这不表示整个候选列表的内部顺序永远不变，也不表示直达没有取消或延误风险。', '',
                      '**建议：保留当前线路作为数据关联和标签验证原型；在声称可靠性感知路由或用户偏好带来推荐收益之前，应另行设计有足够权衡空间的起讫点/出发场景。此次未扩展数据范围。**'])
    else:
        lines.append('存在需要进一步查看的请求状态，详见 CSV；正的时间优势仅表示潜在权衡，不证明模型已产生准确概率或改善推荐。')
    lines.extend(['', '## 边界与复现', '',
                  '- 结论仅适用于本运营日、给定候选集合、请求域和窗口；不覆盖被原始规则排除的接续、其他换乘类型或全网路线。',
                  '- 不是风险预测评估：当前单日历史不满足 v1.1 的概率可用门槛。若请求含无法评分的换乘候选，应整次请求使用 baseline_fallback；当前所有检查请求均属于这种情况。',
                  '- 未来比较须报告所有有效请求的权衡机会率与完整风险评分率，不能只挑选会改变推荐的请求。',
                  '- 尚未确认历史 feed_available_at，分析类别为 retrospective_schedule_based。', '',
                  '需要 Python 3.9 或更高版本。本机使用已安装的 Anaconda Python：', '',
                  '```sh', '/opt/anaconda3/bin/python3 src/evaluation/decision_opportunity.py --output outputs/decision_opportunity/20260917_reproduction',
                  '/opt/anaconda3/bin/python3 -m unittest discover -s tests -p test_decision_opportunity.py', '```', '',
                  '输出目录必须不存在，以免覆盖先前实验。输入 SHA-256、窗口、时间定义和各场景分母保存在 summary.json；逐请求证据见 request_grid.csv 和 boundary_requests.csv。', ''])
    (output / 'report_zh.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'outputs/delay_linkage/20260917/candidate_routes.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/decision_opportunity/20260917')
    parser.add_argument('--date', default='20260917')
    args = parser.parse_args()
    run(args.input, args.output, args.date)


if __name__ == '__main__':
    main()
