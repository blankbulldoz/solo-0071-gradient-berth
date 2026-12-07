# 梯舱数值可复现性复算实验
#
# 目的：在不修改任何生产逻辑的前提下，复算并对比三种梯度归约策略在不同
# 分片大小下的单轮误差、连续轮轨迹、制品身份与留出预测差异。
#
# 生产代码只读调用（import 后原样使用，行号以当前 main 为准）：
#   berth/gradient.py:6-11   片内梯度 = 2*fsum(e*x)/n_k        （片内平均）
#   berth/reduction.py:5-9   片间归约 = fsum(mean_k*n_k)/N     （再加权）
#   berth/update.py:5-9      权重更新 w - rate*g，|w|<=1e100
#   berth/model.py:5-8       predict = bias + fsum(w*x)
#   berth/shards.py:4-6      按训练行顺序切 shard_size 大小的片
#   berth/identity.py:5-10   制品/评估身份 = sha256(规范JSON)  （位级敏感）
#   berth/validation.py:11   输入边界 |x|,|y| <= 1e6
#
# 对比策略（B/C/D 为本脚本离线复算，不属于生产逻辑）：
#   A  现状：片内平均再加权（生产路径原样）
#   B  直接样本累加：片内只传 fsum 部分和，服务端一次 ÷N
#   C  双浮点补偿：片内 Neumaier 得 (hi,lo)，服务端 fsum(全部 hi,lo)
#   D  精确基准：Fraction 任意精度有理数（仅离线，不满足传输约束）
#
# 运行：python3 -I experiments/repro_study.py
# 产物：experiments/repro_report.json

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from berth import gradient as prod_gradient      # 片内平均（生产）
from berth import reduction as prod_reduction    # 片间再加权（生产）
from berth import update as prod_update          # 权重更新（生产）
from berth import model as prod_model            # predict（生产）
from berth import shards as prod_shards          # 分片（生产）
from berth import validation as prod_validation  # 输入边界（生产）
from berth.identity import fingerprint           # 制品指纹（生产）

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# 数据集构造（全部满足 berth/validation.py 边界：|x|,|y|<=1e6，特征<=20，
# 行数 2..1000，train/holdout 均非空）
#
# 主数据集 12 训练行 + 2 留出行，3 特征：
#   f1 主特征  全为 1e6（边界上限）                    -> 谱大端
#   f2 回波特征 999992+u_i，与 f1 近共线               -> X^TX 病态
#   f3 微特征  m_i*1e-3，与 f1 相差 9 个数量级          -> 高动态范围
#   y = s_i*(1e6-0.5) + d_i，s 前 6 行 +1 后 6 行 -1
#
# 初始权重为零 => e_i = -y_i，单样本梯度贡献 -2*y_i*x_ij 量级 ±1e12。
# 构造使 sum(d_i)=0，于是 bias 与 g1 的数学真值严格为 0（强对消探针）；
# g2 真值 ~1.7e5（中对消，条件数 ~1.2e7）；g3 真值 ~1.7e3（良性，κ~1.2）。
# --------------------------------------------------------------------------

# d_i = k_i * 2^-17（二进制精确表示）：y_i = s_i*(1e6-0.5)+d_i 在浮点中精确可存，
# Σy = 0 精确成立（Σs=0 且 Σk=0），于是 bias 与 g1 的数学真值严格为 0。
# k 的选取刻意避免相反数配对（初版 k 含 d_j=-d_i 配对，导致 y_j=-y_i 精确成立、
# 全部舍入误差确定性对消，三种策略输出完全相同——对称性会掩盖归约差异）。
# 该组 k 在 shard_size=5 与 7 时各触发一次 ÷n_k×n_k 往返失败（w2 列，
# 片和 11999.994000595094 在 n=5 下 fl(fl(2s/5)*5) != 2s），使策略 A 与 B
# 在数据集层面可区分；2 的幂尺寸下 ÷2^k 无损，A 与 B 恒位级一致。
K_D = [6, -1, 2, -5, 4, -6, 7, -8, 11, -9, 8, -9]
D = [k * 2.0 ** -17 for k in K_D]
U = [3, 5, 2, 6, 1, 4, 5, 2, 6, 3, 4, 2]
M = [7, -2, 5, -8, 3, -6, 2, 8, -5, 1, -3, 6]
S = [1] * 6 + [-1] * 6

assert sum(K_D) == 0 and sum(D) == 0.0, 'd_i 须严格对消'


def build_main_dataset():
    rows = []
    for i in range(12):
        y = S[i] * (1e6 - 0.5) + D[i]
        # f1=999999.999999（满尾数，乘积占满 53 位 -> 片内和与 ÷n×n 往返产生真实舍入；
        #   真值仍严格为 0：Σe·f1 = f1·Σe = 0，因 Σy=0 在存储浮点值上精确成立）
        # f2=999992.5+u（半整数，乘积落在 0.25 网格 -> 二进制友好对照列）
        # f3=m*1e-3（微特征，与 f1 相差 9 个数量级 -> 高动态范围/谱病态）
        x = [999999.999999, 999992.5 + U[i], M[i] * 1e-3]
        rows.append({'id': f't{i}', 'x': x, 'y': y, 'split': 'train'})
    rows.append({'id': 'h0', 'x': [1e6, 999995.0, 4e-3], 'y': 1e6 - 1.0, 'split': 'holdout'})
    rows.append({'id': 'h1', 'x': [999999.0, 999993.0, -2e-3], 'y': -(1e6 - 2.0), 'split': 'holdout'})
    return {'features': ['f1', 'f2', 'f3'], 'rows': rows}


def build_benign_dataset():
    # 良性对照：低动态范围、无对消，验证同一容差在另一种输入下的结论
    raw = [(0.5, -1.5, 0.25, 1.0), (-1.0, 0.5, -0.5, -0.75), (1.5, 1.0, 0.75, 1.5),
           (-0.25, -1.0, 1.0, 0.5), (0.75, 0.25, -1.0, -1.25), (-1.5, 0.75, 0.5, 0.25),
           (1.0, -0.5, -0.25, 0.9), (-0.75, 1.5, 1.25, -0.4), (0.25, 0.5, -0.75, 1.1),
           (1.25, -1.25, 0.5, -0.6), (-0.5, -0.75, -1.5, 0.35), (0.9, 1.1, 0.6, -1.05)]
    rows = [{'id': f'b{i}', 'x': [a, b, c], 'y': y, 'split': 'train'}
            for i, (a, b, c, y) in enumerate(raw)]
    rows.append({'id': 'bh0', 'x': [0.6, -0.4, 0.8], 'y': 0.7, 'split': 'holdout'})
    rows.append({'id': 'bh1', 'x': [-0.9, 1.2, -0.3], 'y': -0.2, 'split': 'holdout'})
    return {'features': ['g1', 'g2', 'g3'], 'rows': rows}


def check_boundaries(data):
    # 用生产校验函数逐值证明输入落在仓库现有数值边界内
    prod_validation.integer(len(data['features']), 1, 20, '特征数')
    prod_validation.integer(len(data['rows']), 2, 1000, '样本数量')
    for r in data['rows']:
        prod_validation.vector(r['x'], len(data['features']))
        prod_validation.number(r['y'], '目标')
    assert {r['split'] for r in data['rows']} == {'train', 'holdout'}
    return True


# --------------------------------------------------------------------------
# 策略实现
# --------------------------------------------------------------------------

def errors_of(model, rows):
    # 与生产 gradient.py:7 完全相同的误差序列（predict 为生产函数）
    return [prod_model.predict(model['weights'], model['bias'], r['x']) - r['y'] for r in rows]


def strategy_A(shard_rows, model):
    # 现状：生产 compute（片内平均）+ 生产 aggregate（再加权）
    parts = [prod_gradient.compute(model, rows) for rows in shard_rows]
    fake = [{'status': 'done', 'result': p} for p in parts]
    return prod_reduction.aggregate(fake)


def shard_partial_sums(rows, model):
    # B/C 共用的片内部分量：不做 ÷n_k
    errs = errors_of(model, rows)
    d = len(model['weights'])
    return {
        'n': len(rows),
        'sw': [math.fsum(e * r['x'][j] for e, r in zip(errs, rows)) for j in range(d)],
        'sb': math.fsum(errs),
        'sl': math.fsum(e * e for e in errs),
    }


def strategy_B(shard_rows, model):
    # 直接样本累加：传部分和，服务端 fsum 合并后一次 ÷N
    parts = [shard_partial_sums(rows, model) for rows in shard_rows]
    n = sum(p['n'] for p in parts)
    d = len(model['weights'])
    return {'n': n,
            'weight': [2 * math.fsum(p['sw'][j] for p in parts) / n for j in range(d)],
            'bias': 2 * math.fsum(p['sb'] for p in parts) / n,
            'loss': math.fsum(p['sl'] for p in parts) / n}


def neumaier(values):
    # 片内补偿和：返回 (hi, lo)，lo 为补偿项；模拟无 fsum 节点的可行实现
    s, c = 0.0, 0.0
    for v in values:
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s, c


def strategy_C(shard_rows, model):
    # 双浮点补偿：每片每分量传 (hi,lo) 两个 float64，服务端一次 fsum 全部 2K 项
    d = len(model['weights'])
    parts = []
    for rows in shard_rows:
        errs = errors_of(model, rows)
        parts.append({
            'n': len(rows),
            'sw': [neumaier([e * r['x'][j] for e, r in zip(errs, rows)]) for j in range(d)],
            'sb': neumaier(errs),
            'sl': neumaier([e * e for e in errs]),
        })
    n = sum(p['n'] for p in parts)

    def merge(key, idx=None):
        terms = []
        for p in parts:
            hi, lo = p[key][idx] if idx is not None else p[key]
            terms.extend((hi, lo))
        return math.fsum(terms)

    return {'n': n,
            'weight': [2 * merge('sw', j) / n for j in range(d)],
            'bias': 2 * merge('sb') / n,
            'loss': merge('sl') / n}


def strategy_D(shard_rows, model):
    # 精确基准：误差序列取生产 predict 的 float 结果（与 A/B/C 同一输入），
    # 其后全部用 Fraction 精确求和、精确除以 N
    d = len(model['weights'])
    n = sum(len(rows) for rows in shard_rows)
    sw = [Fraction(0) for _ in range(d)]
    sb, sl = Fraction(0), Fraction(0)
    for rows in shard_rows:
        for e, r in zip(errors_of(model, rows), rows):
            fe = Fraction(e)
            for j in range(d):
                sw[j] += fe * Fraction(r['x'][j])
            sb += fe
            sl += fe * fe
    return {'n': n,
            'weight': [2 * sw[j] / n for j in range(d)],
            'bias': 2 * sb / n,
            'loss': sl / n}


STRATEGIES = {'A_mean_weighted': strategy_A, 'B_sum_then_normalize': strategy_B,
              'C_double_double': strategy_C}


# --------------------------------------------------------------------------
# 实验 1：单轮梯度
# --------------------------------------------------------------------------

def grad_components(g):
    return {'w': list(g['weight']), 'b': g['bias']}


def err_metrics(value, exact):
    # value: float，exact: Fraction；返回绝对/相对/ulp 误差（均用 Fraction 精确计算）
    # exact == 0 的分量（强对消探针）相对/ulp 误差无定义，只报绝对误差
    ev = Fraction(value) - exact
    a = abs(ev)
    if exact == 0:
        return {'abs': float(a), 'rel': None, 'ulp': None, 'exact': '0', 'exact_float': 0.0}
    rel = float(a / abs(exact))
    ulp = math.ulp(float(exact))
    return {'abs': float(a), 'rel': rel, 'ulp': float(a / Fraction(ulp)),
            'exact': str(exact), 'exact_float': float(exact)}


def single_round(data, sizes):
    model0 = prod_model.initial(len(data['features']))
    out = {'sizes': sizes, 'exact': None, 'runs': {}, 'spread': {}, 'power2_equiv': {}}
    shard_rows_by_size = {}
    for size in sizes:
        shs = prod_shards.split(data, size, 1)
        shard_rows_by_size[size] = [prod_shards.samples(data, s) for s in shs]
    exact = strategy_D(shard_rows_by_size[sizes[0]], model0)
    out['exact'] = {'w': [str(v) for v in exact['weight']], 'b': str(exact['bias']),
                    'loss': str(exact['loss'])}
    for name, fn in STRATEGIES.items():
        per_size = {}
        for size in sizes:
            g = fn(shard_rows_by_size[size], model0)
            per_size[str(size)] = {
                'w': g['weight'], 'b': g['bias'], 'loss': g['loss'],
                'err_w': [err_metrics(g['weight'][j], exact['weight'][j]) for j in range(3)],
                'err_b': err_metrics(g['bias'], exact['bias']),
            }
        out['runs'][name] = per_size
        # 跨分片离散度：同一策略在不同 shard_size 下结果的两两最大差
        spread = []
        for j in list(range(3)) + ['b']:
            vals = [per_size[s]['w'][j] if j != 'b' else per_size[s]['b'] for s in map(str, sizes)]
            hi, lo = max(vals), min(vals)
            scale = math.ulp(max((abs(v) for v in vals), default=0.0)) or math.ulp(0.0)
            spread.append({'component': f'w{j}' if j != 'b' else 'bias',
                           'max_gap': hi - lo, 'gap_in_ulp_of_max': (hi - lo) / scale})
        out['spread'][name] = spread
    # 2 的幂等价性：所有片大小为 2 的幂时，理论预期 A 与 B 位级一致（÷2^k 无损）
    for size in sizes:
        shs = prod_shards.split(data, size, 1)
        ns = [len(s['rows']) for s in shs]
        all_pow2 = all(k & (k - 1) == 0 for k in ns)
        ga = strategy_A(shard_rows_by_size[size], model0)
        gb = strategy_B(shard_rows_by_size[size], model0)
        identical = (ga['weight'] == gb['weight'] and ga['bias'] == gb['bias'])
        out['power2_equiv'][str(size)] = {'shard_ns': ns, 'all_pow2': all_pow2,
                                          'A_bit_identical_to_B': identical}
    return out


# --------------------------------------------------------------------------
# 实验 1b：÷n×n 往返失败探针（gradient.py:9 与 reduction.py:9 的逐片舍入）
# --------------------------------------------------------------------------

def roundtrip_probe(data, sizes):
    # 定位数据集中实际发生的往返失败：对每片每分量检查 fl(fl(2s/n)*n) != 2s
    model0 = prod_model.initial(len(data['features']))
    found = []
    for size in sizes:
        shs = prod_shards.split(data, size, 1)
        for s in shs:
            rows = prod_shards.samples(data, s)
            errs = errors_of(model0, rows)
            n = len(rows)
            for j in range(len(data['features'])):
                sv = math.fsum(e * r['x'][j] for e, r in zip(errs, rows))
                q = 2 * sv / n
                rt = q * n
                if rt != 2 * sv:
                    found.append({'shard_size': size, 'shard': s['id'], 'component': f'w{j}',
                                  'n': n, 'shard_sum': sv, 'roundtrip_err': rt - 2 * sv,
                                  'ulp_of_sum': math.ulp(sv)})
    # 对照：同样的片和在 n 为 2 的幂时往返恒无损
    pow2_check = all(math.ldexp(2 * sv, -k) * 2 ** k == 2 * sv
                     for sv in (11999.994000595094, 1.5, 2 ** 53 + 2.0) for k in range(1, 11))
    return {'failures': found, 'pow2_roundtrip_always_lossless': pow2_check}


# --------------------------------------------------------------------------
# 实验 2：连续轮轨迹
# --------------------------------------------------------------------------

def exact_trajectory(data, rounds, rate):
    # 全 Fraction 精确轨迹（predict、归约、更新全部精确），作为参照
    rows = [r for r in data['rows'] if r['split'] == 'train']
    xs = [[Fraction(v) for v in r['x']] for r in rows]
    ys = [Fraction(r['y']) for r in rows]
    n = len(rows)
    d = len(xs[0])
    w = [Fraction(0)] * d
    b = Fraction(0)
    eta = Fraction(rate)
    snaps = {}
    for rnd in range(1, rounds + 1):
        errs = [b + sum(w[j] * x[j] for j in range(d)) - y for x, y in zip(xs, ys)]
        gw = [2 * sum(e * x[j] for e, x in zip(errs, xs)) / n for j in range(d)]
        gb = 2 * sum(errs) / n
        w = [w[j] - eta * gw[j] for j in range(d)]
        b = b - eta * gb
        if rnd in (1, 2, 5, 10, 20, 50, 100):
            # 轨迹快照只保留正确舍入的 float（float64 实现的最优可达值）；
            # 完整有理数分子随轮次增长，无传输/存储意义
            snaps[rnd] = {'w': [float(v) for v in w], 'b': float(b)}
    return w, b, snaps


def multi_round(data, rate, rounds, configs):
    rows_train = [r for r in data['rows'] if r['split'] == 'train']
    d = len(data['features'])
    # 谱半径上界（trace）用于说明学习率选择：eta*lambda_max <= eta*trace(A) < 1
    trace = 2 * sum(sum(v * v for v in r['x']) + 1.0 for r in rows_train) / len(rows_train)
    w_exact, b_exact, exact_snaps = exact_trajectory(data, rounds, rate)
    models, series = {}, {}
    for name, size in configs:
        models[(name, size)] = prod_model.initial(d)
        series[(name, size)] = []
    shard_rows = {}
    for _, size in configs:
        if size not in shard_rows:
            shs = prod_shards.split(data, size, 1)
            shard_rows[size] = [prod_shards.samples(data, s) for s in shs]
    for rnd in range(1, rounds + 1):
        for key in models:
            name, size = key
            g = STRATEGIES[name](shard_rows[size], models[key])
            models[key] = prod_update.descend(models[key], g, rate)
        if rnd in (1, 2, 5, 10, 20, 50, 100):
            # 跨配置最大权重差 & 各配置与同轮精确轨迹快照的偏差
            ws = [models[k]['weights'] + [models[k]['bias']] for k in models]
            gap = max(max(abs(a - c) for a, c in zip(ws[i], ws[j]))
                      for i in range(len(ws)) for j in range(i + 1, len(ws)))
            snap = exact_snaps[rnd]
            exact_flat = snap['w'] + [snap['b']]
            dev = {f'{n}@{s}': max(abs(a - c) for a, c in zip(models[(n, s)]['weights'] + [models[(n, s)]['bias']], exact_flat))
                   for (n, s) in models}
            for key in models:
                series[key].append({'round': rnd, 'cross_gap': gap, 'vs_exact': dev[f'{key[0]}@{key[1]}']})
    # 线性累积检验：cross_gap ~ k*R 的斜率（R>=10 段）
    pts = [(rec['round'], rec['cross_gap']) for rec in series[configs[0]] if rec['round'] >= 10]
    if len(pts) >= 2:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    else:
        slope = None
    return {'rate': rate, 'rounds': rounds, 'trace_bound': trace,
            'eta_times_trace': rate * trace,
            'configs': [f'{n}@{s}' for n, s in configs],
            'samples': {f'{n}@{s}': series[(n, s)] for n, s in configs},
            'linear_slope_per_round': slope,
            'final_models': {f'{n}@{s}': {'w': models[(n, s)]['weights'], 'b': models[(n, s)]['bias']}
                             for n, s in configs},
            'exact_final': {'w': [float(v) for v in w_exact], 'b': float(b_exact)},
            'exact_snaps': exact_snaps}


# --------------------------------------------------------------------------
# 实验 3：制品身份与留出预测
# --------------------------------------------------------------------------

def artifact_id(dataset_id, rnd, plan, model):
    # 与 berth/artifacts.py:10-11 相同的 payload 结构
    return fingerprint({'dataset': dataset_id, 'round': rnd, 'plan': plan, 'model': model})


def holdout_mse(data, model):
    # 与 berth/evaluation.py:13-19 相同公式（生产 predict + fsum 均方）
    rows = [r for r in data['rows'] if r['split'] == 'holdout']
    sq = []
    for r in rows:
        v = prod_model.predict(model['weights'], model['bias'], r['x'])
        sq.append((v - r['y']) ** 2)
    return math.fsum(sq) / len(rows)


def artifact_study(data, mr, sizes_for_plans, rate, rounds):
    ds_id = fingerprint(data)
    out = {'dataset_id': ds_id, 'by_config': {}, 'plan_only_change': None}
    for key, final in mr['final_models'].items():
        name, size = key.split('@'); size = int(size)
        plan = {'id': 'p', 'dataset': ds_id, 'rounds': rounds, 'rate': rate, 'shard_size': size}
        model = {'weights': final['w'], 'bias': final['b']}
        out['by_config'][key] = {
            'artifact_id': artifact_id(ds_id, rounds, plan, model),
            'holdout_mse': holdout_mse(data, model),
            'pred_h0': prod_model.predict(model['weights'], model['bias'],
                                          [r for r in data['rows'] if r['id'] == 'h0'][0]['x']),
        }
    # 演示：数值位级完全一致、仅 plan.shard_size 不同 -> 制品身份仍然分裂
    some = next(iter(mr['final_models'].values()))
    model = {'weights': some['w'], 'bias': some['b']}
    ids = {}
    for size in sizes_for_plans:
        plan = {'id': 'p', 'dataset': ds_id, 'rounds': rounds, 'rate': rate, 'shard_size': size}
        ids[str(size)] = artifact_id(ds_id, rounds, plan, model)
    out['plan_only_change'] = {'same_model_bits': True, 'ids': ids,
                               'distinct': len(set(ids.values()))}
    return out


# --------------------------------------------------------------------------
# 实验 4：容差误判矩阵
# --------------------------------------------------------------------------

def tolerance_matrix(single, sizes):
    # 容差误判分析：同一 (rtol, atol) 对每个 策略×分量×分片 分别判定
    #   pass = |err| <= atol + rtol*|exact|（exact=0 时退化为纯绝对容差）
    # 输出每个判定的跨分片稳定性：同一策略同一分量在不同 shard_size 下
    # 结论是否翻转（翻转即"调整分片大小导致同一容差误判"的直接证据）
    cases = [('rel_1e-9', 1e-9, 0.0), ('rel_5e-10', 5e-10, 0.0),
             ('abs_1e-3', 0.0, 1e-3), ('abs_1e-4', 0.0, 1e-4)]
    grids = {}
    for label, rtol, atol in cases:
        table = {}
        for name in STRATEGIES:
            for comp in ['w0', 'w1', 'w2', 'bias']:
                verdicts = {}
                for size in map(str, sizes):
                    recs = single['runs'][name][size]
                    em = recs['err_b'] if comp == 'bias' else recs['err_w'][int(comp[1])]
                    limit = atol + rtol * abs(em['exact_float'])
                    verdicts[size] = 'pass' if em['abs'] <= limit else 'FAIL'
                flips = sum(1 for a, b in zip(verdicts.values(), list(verdicts.values())[1:]) if a != b)
                table.setdefault(name, {})[comp] = {'by_size': verdicts, 'flips': flips}
        grids[label] = {'rtol': rtol, 'atol': atol, 'verdicts': table}
    # 判别带：w1 上能把"A/B 的最坏分片"与"C 的任意分片"分开的 rtol 区间
    band = {}
    for comp_i, comp in [(1, 'w1')]:
        ab_worst = max(single['runs'][n][s]['err_w'][comp_i]['rel']
                       for n in ('A_mean_weighted', 'B_sum_then_normalize') for s in map(str, sizes))
        ab_best = min(single['runs'][n][s]['err_w'][comp_i]['rel']
                      for n in ('A_mean_weighted', 'B_sum_then_normalize') for s in map(str, sizes))
        c_all = [single['runs']['C_double_double'][s]['err_w'][comp_i]['rel'] for s in map(str, sizes)]
        band[comp] = {'AB_rel_range': [ab_best, ab_worst], 'C_rel_range': [min(c_all), max(c_all)],
                      'note': 'rtol 落在 (C_max, AB_max) 内时 C 全分片通过而 A/B 在最坏分片失败；'
                              'rtol 落在 (AB_min, AB_max) 内时 A/B 的判定随分片翻转'}
    return {'grids': grids, 'discriminating_band': band}


# --------------------------------------------------------------------------

def main():
    data = build_main_dataset()
    benign = build_benign_dataset()
    check_boundaries(data)
    check_boundaries(benign)

    sizes = [1, 2, 3, 4, 5, 6, 7, 8, 12]
    single = single_round(data, sizes)
    single_benign = single_round(benign, sizes)
    probe = roundtrip_probe(data, sizes)

    rate, rounds = 2e-13, 100
    configs = [('A_mean_weighted', 3), ('A_mean_weighted', 4), ('A_mean_weighted', 5),
               ('A_mean_weighted', 8),
               ('B_sum_then_normalize', 3), ('B_sum_then_normalize', 5),
               ('B_sum_then_normalize', 8),
               ('C_double_double', 3), ('C_double_double', 8)]
    mr = multi_round(data, rate, rounds, configs)

    art = artifact_study(data, mr, [3, 4, 8], rate, rounds)
    tol = tolerance_matrix(single, sizes)
    tol_benign = tolerance_matrix(single_benign, sizes)

    report = {
        'meta': {
            'python': sys.version.split()[0],
            'production_refs': {
                'shard_mean': 'berth/gradient.py:9  (2*fsum(e*x)/n_k)',
                'reduce': 'berth/reduction.py:9  (fsum(mean_k*n_k)/N)',
                'descend': 'berth/update.py:6-8  (w-rate*g, |w|<=1e100)',
                'predict': 'berth/model.py:6  (bias+fsum(w*x))',
                'split': 'berth/shards.py:4-6  (row-order chunks)',
                'artifact_id': 'berth/artifacts.py:10-11 + berth/identity.py:9-10',
                'input_bounds': 'berth/validation.py:11  (|x|,|y|<=1e6)',
            },
            'transfer_floats_per_shard': {
                'A_mean_weighted': 'd+3 (mean_w[d], bias, loss, n)',
                'B_sum_then_normalize': 'd+3 (sum_w[d], sum_b, sum_l, n)',
                'C_double_double': '2d+5 ((hi,lo) pairs + n)',
                'D_exact_fraction': '不满足传输约束（分子位长随样本数增长），仅离线基准',
            },
        },
        'dataset_main': {
            'n_train': 12, 'n_holdout': 2, 'features': data['features'],
            'rows': data['rows'],
            'design': {'sum_d': sum(D), 'sum_s_u': sum(s * u for s, u in zip(S, U)),
                       'sum_s_m': sum(s * m for s, m in zip(S, M))},
        },
        'single_round_main': single,
        'single_round_benign': single_benign,
        'roundtrip_probe': probe,
        'multi_round': mr,
        'artifacts': art,
        'tolerance_main': tol,
        'tolerance_benign': tol_benign,
    }
    out = HERE / 'repro_report.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f'written: {out}')


if __name__ == '__main__':
    main()
