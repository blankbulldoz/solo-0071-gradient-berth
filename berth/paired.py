"""设备级配对统计：行级平方误差配对、以设备为独立判断单位的区间与检验。

业务语义（见任务交接约定）：
- 同一设备连续采集的 8 行共享设备条件，行之间不独立；独立判断单位是设备。
- 配对差定义为 ``improvement = MSE_left - MSE_right``（或基线减分支），
  正值表示右侧（新分支）平方误差更低。
- 设备级配对差 ``d_d = mean_{r in device d}(s_left,r - s_right,r)``；
  每台设备 8 行时，设备差的均值恰好等于全局 MSE 差。
- 区间使用配对 t 区间（df=设备数-1）与固定种子的设备自助法百分位区间；
  另给精确符号检验与 Wilcoxon 符号秩检验（无结时精确）。
所有计算仅用 Python 标准库，数值可复算。
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict

from .errors import require


TWO_SIDED_T_TABLE = {
    1: 12.706204736, 2: 4.30265273, 3: 3.182446305, 4: 2.776445105,
    5: 2.570581836, 6: 2.446911849, 7: 2.364624252, 8: 2.306004135,
    9: 2.262157163, 10: 2.228138852, 11: 2.20098516, 12: 2.17881283,
    13: 2.160368652, 14: 2.144786688, 15: 2.131449546, 16: 2.119905299,
    17: 2.109815578, 18: 2.10092204, 19: 2.093024054, 20: 2.085963447,
    21: 2.079613845, 22: 2.073873068, 23: 2.06865761, 24: 2.063898562,
    25: 2.059538553, 26: 2.055529439, 27: 2.051830516, 28: 2.048407142,
    29: 2.045229642, 30: 2.042272456, 40: 2.02107539, 60: 2.000297821,
    120: 1.979930431, 10**9: 1.959963985,
}


def mean(values):
    values = list(values)
    require(values, '统计样本不能为空')
    return math.fsum(values) / len(values)


def sample_sd(values):
    values = list(values)
    n = len(values)
    if n < 2:
        return 0.0
    m = math.fsum(values) / n
    var = math.fsum((x - m) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(var, 0.0))


def _gammaln(x):
    return math.lgamma(x)


def _betacf(a, b, x, itmax=300, eps=3e-14, eps2=1e-300):
    """Numerical Recipes 连分式求不完全 Beta 的连分式部分。"""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < eps2:
        d = eps2
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < eps2:
            d = eps2
        c = 1.0 + aa / c
        if abs(c) < eps2:
            c = eps2
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < eps2:
            d = eps2
        c = 1.0 + aa / c
        if abs(c) < eps2:
            c = eps2
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = _gammaln(a + b) - _gammaln(a) - _gammaln(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    """双侧 t 检验 p 值（t 分布 survival 的两倍）。"""
    if df <= 0:
        return None
    t = abs(t)
    x = df / (df + t * t)
    return max(0.0, min(1.0, regularized_incomplete_beta(x, df / 2.0, 0.5)))


def t_critical(df, confidence=0.95):
    """常用自由度的 t 分位表 + 二分回退，返回双侧 confidence 临界值。"""
    target = 1.0 - (1.0 - confidence) / 2.0  # CDF 目标分位
    if int(df) == df and int(df) in TWO_SIDED_T_TABLE:
        return TWO_SIDED_T_TABLE[int(df)]
    lo, hi = 0.0, 1000.0
    for _ in range(80):
        mid = (lo + hi) / 2
        cdf = 1.0 - t_two_sided_p(mid, df) / 2.0
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def t_interval(values, confidence=0.95):
    """配对均值的配对 t 置信区间。返回 dict（含均值、SE、t、df、p、上下界）。"""
    n = len(values)
    m = mean(values)
    sd = sample_sd(values)
    se = sd / math.sqrt(n) if n else 0.0
    df = n - 1
    tcrit = t_critical(df, confidence) if n > 1 else float('nan')
    half = tcrit * se if n > 1 else float('nan')
    tstat = m / se if se > 0 else float('inf') if m != 0 else 0.0
    p = t_two_sided_p(tstat, df) if n > 1 else None
    return {'method': 'paired-t', 'confidence': confidence, 'n_units': n, 'mean': m,
            'sd': sd, 'se': se, 'df': df, 't': tstat, 'p_two_sided': p,
            'critical_t': tcrit, 'half_width': half,
            'low': m - half if n > 1 else None, 'high': m + half if n > 1 else None}


def bootstrap_interval(values, confidence=0.95, draws=20000, seed=20261207):
    """设备单位自助法百分位区间（固定种子，可复算）。"""
    values = list(values)
    n = len(values)
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(math.fsum(sample) / n)
    stats.sort()
    lo_idx = int(round((1 - confidence) / 2 * (draws - 1)))
    hi_idx = int(round((1 + confidence) / 2 * (draws - 1)))
    return {'method': 'device-bootstrap-percentile', 'confidence': confidence, 'draws': draws,
            'seed': seed, 'n_units': n, 'mean': mean(values),
            'low': stats[lo_idx], 'high': stats[hi_idx]}


def sign_test_p(deltas):
    """精确双侧符号检验；0 差不计入。"""
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    n = pos + neg
    if n == 0:
        return {'n_nonzero': 0, 'positive': 0, 'negative': 0, 'p_two_sided': 1.0, 'method': 'exact-binomial-sign'}
    k = min(pos, neg)
    tail = math.fsum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    p = min(1.0, 2.0 * tail)
    return {'method': 'exact-binomial-sign', 'n_nonzero': n, 'positive': pos, 'negative': neg,
            'zero': len(deltas) - n, 'p_two_sided': p}


def wilcoxon_signed_rank_p(deltas):
    """无结时精确 Wilcoxon 符号秩检验（秩和子集和 DP），双侧 p。"""
    pairs = [(abs(d), d) for d in deltas if d != 0]
    n = len(pairs)
    if n < 2:
        return {'method': 'exact-wilcoxon-signed-rank', 'n': n, 'p_two_sided': None, 'reason': '非零配对不足'}
    absvals = [a for a, _ in pairs]
    if len(set(absvals)) != n:
        return {'method': 'exact-wilcoxon-signed-rank', 'n': n, 'p_two_sided': None,
                'reason': '存在相同绝对差的结，精确秩检验未启用（请以符号检验/t 区间为准）'}
    order = sorted(range(n), key=lambda i: absvals[i])
    ranks = [0] * n
    for rank, idx in enumerate(order, start=1):
        ranks[idx] = rank
    w_plus = sum(ranks[i] for i, (_, d) in enumerate(pairs) if d > 0)
    total = n * (n + 1) // 2
    # DP：选若干秩为正，统计每个 W+ 的子集数
    dp = [0] * (total + 1)
    dp[0] = 1
    for r in range(1, n + 1):
        for s in range(total, r - 1, -1):
            dp[s] += dp[s - r]
    observed_tail = sum(dp[s] for s in range(0, min(w_plus, total - w_plus) + 1))
    p = min(1.0, 2.0 * observed_tail / (2 ** n))
    return {'method': 'exact-wilcoxon-signed-rank', 'n': n, 'w_plus': w_plus, 'w_minus': total - w_plus,
            'p_two_sided': p}


def pair_evaluations(eval_left, eval_right):
    """把两次留出评估按行身份配对；校验同一批行。

    返回有序行配对列表与配对就绪信息。``left``/``right`` 为 evaluation.evaluate
    的返回记录（含 rows）。
    """
    left_rows = eval_left['rows']
    right_rows = eval_right['rows']
    reasons = []
    left_ids = [r['id'] for r in left_rows]
    right_ids = [r['id'] for r in right_rows]
    if len(left_ids) != len(right_ids):
        reasons.append(f'评估行数不一致：左 {len(left_ids)} 行 / 右 {len(right_ids)} 行')
    map_right = {r['id']: r for r in right_rows}
    pairs = []
    missing = []
    for lr in left_rows:
        rr = map_right.get(lr['id'])
        if rr is None:
            missing.append(lr['id'])
            continue
        pairs.append({'id': lr['id'], 'device': lr.get('device'), 'material': lr.get('material'),
                      'target': lr['target'], 'pred_left': lr['prediction'], 'pred_right': rr['prediction'],
                      'square_left': lr['square'], 'square_right': rr['square'],
                      'delta': lr['square'] - rr['square']})
    if missing:
        reasons.append('右侧缺少行身份：' + ','.join(missing[:8]) + ('…' if len(missing) > 8 else ''))
    if set(left_ids) != set(right_ids):
        reasons.append('两侧行身份集合不相同，不能逐行配对')
    devices_left = OrderedDict()
    for r in left_rows:
        devices_left.setdefault(r.get('device'), []).append(r['id'])
    devices_right = OrderedDict()
    for r in right_rows:
        devices_right.setdefault(r.get('device'), []).append(r['id'])
    if set(devices_left) != set(devices_right):
        reasons.append('两侧设备清单不一致')
    for dev, ids in devices_left.items():
        if dev is None:
            reasons.append('存在未携带设备身份的行，不能以设备为独立单位复核')
            break
        if devices_right.get(dev) != ids:
            reasons.append(f'设备 {dev} 的行清单或顺序在两侧不一致')
            break
    readiness = {'paired': not reasons and bool(pairs), 'reasons': reasons,
                 'n_rows': len(pairs), 'n_devices': len(devices_left),
                 'rows_per_device': sorted({len(v) for v in devices_left.values()}),
                 'device_ids': list(devices_left.keys())}
    return pairs, readiness


def device_units(pairs, left_key='square_left', right_key='square_right'):
    """聚合到设备级：每台设备两侧的平均平方误差与配对差。"""
    groups = OrderedDict()
    for p in pairs:
        groups.setdefault(p['device'], []).append(p)
    units = []
    for dev, rows in groups.items():
        ml = mean(r[left_key] for r in rows)
        mr = mean(r[right_key] for r in rows)
        units.append({'device': dev, 'n_rows': len(rows), 'mse_left': ml, 'mse_right': mr,
                      'delta': ml - mr})
    return units


def concentration(units, delta_key='delta', meaningful=0.02):
    """收益集中度：正收益设备数、超过业务门槛的设备数、前 k 台占全部正收益之和的比例。"""
    deltas = sorted((u[delta_key] for u in units), reverse=True)
    positive_sum = math.fsum(max(d, 0.0) for d in deltas)
    top3 = math.fsum(deltas[:3])
    top3_positive = math.fsum(max(d, 0.0) for d in deltas[:3])
    return {
        'positive_devices': sum(1 for d in deltas if d > 0),
        'meaningful_positive_devices': sum(1 for d in deltas if d >= meaningful),
        'meaningful_threshold': meaningful,
        'negative_devices': sum(1 for d in deltas if d < 0),
        'top3_share_of_positive_gain': (top3_positive / positive_sum) if positive_sum > 0 else None,
        'top3_delta_sum': top3,
        'largest_device_delta': deltas[0] if deltas else None,
        'herfindahl_positive': math.fsum((max(d, 0.0) / positive_sum) ** 2 for d in deltas) if positive_sum > 0 else None,
    }


def analyze_pair(eval_left, eval_right, *, label_left='left', label_right='right',
                 confidence=0.95, bootstrap_draws=20000, seed=20261207):
    """完整配对分析：行级描述 + 设备级推断 + 集中度。"""
    pairs, readiness = pair_evaluations(eval_left, eval_right)
    result = {'label_left': label_left, 'label_right': label_right, 'readiness': readiness}
    if not readiness['paired']:
        result['analysis'] = None
        return result
    row_deltas = [p['delta'] for p in pairs]
    units = device_units(pairs)
    dev_deltas = [u['delta'] for u in units]
    mse_left = mean(p['square_left'] for p in pairs)
    mse_right = mean(p['square_right'] for p in pairs)
    tci = t_interval(dev_deltas, confidence)
    bci = bootstrap_interval(dev_deltas, confidence, bootstrap_draws, seed)
    sign = sign_test_p(dev_deltas)
    wil = wilcoxon_signed_rank_p(dev_deltas)
    conc = concentration(units)
    row_diff_sq = math.fsum(d * d for d in row_deltas) / len(row_deltas)
    result['analysis'] = {
        'mse_left': mse_left, 'mse_right': mse_right,
        'mean_paired_delta': mse_left - mse_right,  # 与设备均值差一致（等行/设备时）
        'row_level': {
            'n_rows': len(pairs),
            'delta_definition': 'square_left - square_right；正值=右侧误差更小',
            'mean_delta': mean(row_deltas), 'sd_delta': sample_sd(row_deltas),
            'rms_delta': math.sqrt(row_diff_sq),
            'min_delta': min(row_deltas), 'max_delta': max(row_deltas),
            'left_better_rows': sum(1 for d in row_deltas if d < -1e-12),
            'right_better_rows': sum(1 for d in row_deltas if d > 1e-12),
            'tied_rows': sum(1 for d in row_deltas if abs(d) <= 1e-12),
            'largest_abs_row_delta': max(abs(d) for d in row_deltas),
        },
        'device_level': {
            'n_devices': len(units), 'rows_per_device': readiness['rows_per_device'],
            'units': units,
            'paired_t': tci, 'bootstrap': bci, 'sign_test': sign, 'wilcoxon': wil,
            'concentration': conc,
        },
    }
    return result


def gate_check(base_mse, branch_mse, min_drop=0.02):
    """业务硬门槛：分支相对共同起点的平均 MSE 至少下降 min_drop。"""
    drop = base_mse - branch_mse
    return {'min_drop': min_drop, 'base_mse': base_mse, 'branch_mse': branch_mse,
            'drop': drop, 'pass_point_gate': drop + 1e-12 >= min_drop}


def decide_branch(gain_analysis, gate, *, min_device_support=12, max_top3_share=0.85):
    """把统计证据与业务门槛映射为可解释结论。

    gain_analysis 是 analyze_pair(base_eval, branch_eval) 的结果（delta=基线-分支，
    正值表示分支改善）。返回 verdict 与逐条理由；本函数不做跨检查点判断。
    设备支持面按“降幅达到业务门槛 0.02 的设备数”计，避免噪声级正差冒充支持。
    """
    reasons = []
    if gain_analysis.get('analysis') is None:
        return {'verdict': 'unpaired', 'reasons': gain_analysis['readiness']['reasons']}
    a = gain_analysis['analysis']
    dev = a['device_level']
    tci = dev['paired_t']
    bci = dev['bootstrap']
    conc = dev['concentration']
    drop = a['mean_paired_delta']
    ci_low, ci_high = tci['low'], tci['high']
    boot_low, boot_high = bci['low'], bci['high']
    support = conc['meaningful_positive_devices']
    broad = support >= min_device_support
    concentrated = (conc['top3_share_of_positive_gain'] is not None
                    and conc['top3_share_of_positive_gain'] >= max_top3_share) or support <= 5
    ci_positive = ci_low is not None and ci_low > 0
    ci_crosses_zero = ci_low is None or ci_high is None or (ci_low <= 0 < ci_high) or (ci_low < 0 <= ci_high)
    if not gate['pass_point_gate']:
        verdict = 'below_business_gate'
        reasons.append(f'平均 MSE 降幅 {drop:.6f} 未达业务门槛 {gate["min_drop"]:.2f}（点估计）')
    elif ci_positive and broad and not concentrated:
        verdict = 'robust_continue'
        reasons.append(f'平均降幅 {drop:.6f}≥{gate["min_drop"]:.2f}；设备配对 t 95% CI [{ci_low:.6f}, {ci_high:.6f}] 全正；'
                       f'{support}/{dev["n_devices"]} 台设备降幅≥{gate["min_drop"]:.2f}，收益未集中（前 3 台占比 '
                       f'{conc["top3_share_of_positive_gain"]:.2f}）')
    elif gate['pass_point_gate'] and concentrated:
        verdict = 'gate_passes_but_concentrated'
        reasons.append(f'平均降幅 {drop:.6f} 达到门槛，但收益集中于少数设备：仅 {support}/{dev["n_devices"]} 台设备降幅≥'
                       f'{gate["min_drop"]:.2f}（严格为正 {conc["positive_devices"]} 台），前 3 台占正收益 '
                       f'{conc["top3_share_of_positive_gain"]:.2f}；'
                       f'设备 t CI [{ci_low:.6f}, {ci_high:.6f}]，自助 CI [{boot_low:.6f}, {boot_high:.6f}]；'
                       '设备是独立判断单位，不能把少数设备的收益推广到机队')
    elif ci_crosses_zero:
        verdict = 'gate_passes_but_uncertain'
        reasons.append(f'平均降幅 {drop:.6f} 达到点门槛，但 16 台设备配对差的 95% CI 跨 0'
                       f'（t [{ci_low:.6f}, {ci_high:.6f}]；自助 [{boot_low:.6f}, {boot_high:.6f}]），方向证据不足')
    else:
        verdict = 'gate_passes_but_weak_support'
        reasons.append(f'平均降幅 {drop:.6f} 达标，但设备支持面不足（{support}/{dev["n_devices"]} 台降幅≥{gate["min_drop"]:.2f}）')
    reasons.append(f'观察单位：{dev["n_devices"]} 台设备 × 每台 {dev["rows_per_device"]} 行 = {a["row_level"]["n_rows"]} 行；'
                   '行内相关，推断只在设备层进行')
    return {'verdict': verdict, 'reasons': reasons,
            'ci_t': [ci_low, ci_high], 'ci_bootstrap': [boot_low, boot_high],
            'sign_test': dev['sign_test'], 'wilcoxon': dev['wilcoxon'], 'concentration': conc}


def compare_branches(ab_analysis):
    """A/B 配对分析（delta=MSE_A-MSE_B，正=B 更好）的赢家判定。"""
    if ab_analysis.get('analysis') is None:
        return {'winner': 'unpaired', 'reasons': ab_analysis['readiness']['reasons']}
    a = ab_analysis['analysis']
    tci = a['device_level']['paired_t']
    bci = a['device_level']['bootstrap']
    delta = a['mean_paired_delta']
    if tci['low'] is not None and tci['low'] > 0 and bci['low'] > 0:
        winner = 'B'
        why = f'Δ=MSE_A-MSE_B={delta:.6f}>0，设备 t CI [{tci["low"]:.6f},{tci["high"]:.6f}] 与自助 CI [{bci["low"]:.6f},{bci["high"]:.6f}] 均全正，B 显著更低'
    elif tci['high'] is not None and tci['high'] < 0 and bci['high'] < 0:
        winner = 'A'
        why = f'Δ={delta:.6f}<0，两个设备级 95% CI 均全负，A 显著更低'
    else:
        winner = 'tie_or_uncertain'
        why = f'Δ={delta:.6f}，t CI [{tci["low"]:.6f},{tci["high"]:.6f}] / 自助 [{bci["low"]:.6f},{bci["high"]:.6f}] 跨 0，无法区分两支'
    return {'winner': winner, 'reason': why, 'delta': delta,
            'ci_t': [tci['low'], tci['high']], 'ci_bootstrap': [bci['low'], bci['high']],
            'row_level': a['row_level'], 'device_concentration': a['device_level']['concentration']}
