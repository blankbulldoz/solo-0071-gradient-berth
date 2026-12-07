"""跨输入契约的模型热启动（任务 D4 · 输入契约）。

不同传感器版本的训练集可能改变字段顺序、单位，或把若干旧字段线性合成为
新列。本模块在旧制品与新数据集之间建立显式线性契约，并把旧模型迁移到新的
特征坐标。

契约方向（与代入方向一致）::

    old_j = offset_j + sum_k A[j][k] * new_k

旧制品是带偏置的线性模型 ``y = b + sum_j w_j * old_j``，代入契约后得到
新坐标下的精确模型::

    w'_k = sum_j w_j * A[j][k]
    b'   = b + sum_j w_j * offset_j

特征重排（置换矩阵）、单位变换（对角缩放，含温度这类带常数偏移的换算）、
多个旧列共用一个新列（A 的多行共享同一列）都是上式的特例，均可精确保持
旧制品预测。

当某个旧特征的关系缺失时，它对应的旧贡献 ``w_j * old_j`` 无法在新坐标中
确定：分析结果会逐项列出不可确定的旧贡献，并给出两种可复算的近似解释——

* ``drop``：把已覆盖部分按代数迁移，缺失贡献视为零（等价于丢弃这些旧列）；
* ``fit_train``：用按行身份配对的训练行，对“旧预测 − 已迁移部分预测”
  （即缺失贡献总量）在新特征上做最小二乘仿射补全。

所有候选都在新数据集的配对留出行上实测保持误差（并附带新留出目标 MSE）。
操作者给出留出误差上限后，执行入口只接受上限内的显式选择，否则拒绝建制品；
也可以显式 ``reject`` 并留下审计记录。新制品以新数据集指纹为身份绑定，
旧制品及其推理/评估路径完全不变。
"""

import math

from .errors import DomainError, require
from .identity import fingerprint
from .model import predict
from .datasets import partition
from .artifacts import find as find_artifact
from .events import append
from .validation import number, name, integer


CAP_METRICS = ('mse', 'max_abs', 'target_mse')
# 决策别名 -> 规范决策
CHOICE_ALIASES = {
    'plan': 'plan', 'analyze': 'plan', '': 'plan',
    'exact': 'exact', 'accept_exact': 'exact',
    'drop': 'drop', 'approx_drop': 'drop',
    'fit': 'fit_train', 'fit_train': 'fit_train', 'approx_fit': 'fit_train',
    'reject': 'reject',
    'accept': 'recommended', 'approve': 'recommended',
}
STRATEGY_LABELS = {
    'exact': '契约精确迁移',
    'drop': '丢弃未覆盖旧贡献（零贡献近似）',
    'fit_train': '配对训练最小二乘补全',
}


# ---------------------------------------------------------------------------
# 关系规范化
# ---------------------------------------------------------------------------

def _entry_from_matrix(body, old_names, new_names):
    """接受字面矩阵形式：matrix/A 为 p_old x p_new 系数，offsets/c 为常数偏移。"""
    raw_a = body.get('matrix', body.get('A'))
    if raw_a is None:
        return None
    require(isinstance(raw_a, list) and 1 <= len(raw_a) <= len(old_names),
            '关系矩阵行数须与旧特征数一致（至多 20）')
    raw_c = body.get('offsets', body.get('c', []))
    require(isinstance(raw_c, list), '常数偏移须为列表')
    entries = []
    for j, row in enumerate(raw_a):
        require(isinstance(row, list) and len(row) == len(new_names),
                f'关系矩阵第 {j + 1} 行宽度须等于新特征数 {len(new_names)}')
        offset = number(raw_c[j] if j < len(raw_c) else 0.0,
                        f'旧特征「{old_names[j]}」常数偏移')
        terms = []
        for k, coef in enumerate(row):
            coef = number(coef, f'矩阵系数 {old_names[j]}->{new_names[k]}')
            if coef != 0.0:
                terms.append({'new': new_names[k], 'coef': coef})
        entries.append({'old': old_names[j], 'offset': offset, 'terms': terms})
    return entries


def normalize_relations(raw, old_names, new_names):
    """把多种关系写法规范化为 A（p x q）、c（p）、covered（p）与条目列表。

    方向固定为 ``旧特征 = offset + Σ coef * 新特征``。缺失的旧特征对应零行且
    covered=False，与“显式给出零系数关系”区分开。
    """
    old_index = {n: i for i, n in enumerate(old_names)}
    new_index = {n: i for i, n in enumerate(new_names)}

    if raw is None:
        raw = []
    if isinstance(raw, dict):
        entries = []
        for old_name, spec in raw.items():
            if isinstance(spec, dict):
                entries.append({**spec, 'old': old_name})
            else:
                raise DomainError('关系对象的每个值须为关系条目对象')
    elif isinstance(raw, list):
        entries = raw
    else:
        raise DomainError('线性关系须为列表或按旧特征名索引的对象')
    require(len(entries) <= 20, '关系条目数须在 20 以内')

    a = [[0.0] * len(new_names) for _ in old_names]
    c = [0.0] * len(old_names)
    covered = [False] * len(old_names)
    normalized = []
    for pos, entry in enumerate(entries):
        require(isinstance(entry, dict), f'第 {pos + 1} 条关系须为对象')
        require(isinstance(entry.get('old'), str), f'第 {pos + 1} 条关系缺少旧特征名')
        old_name = name(entry['old'])
        require(old_name in old_index, f'关系引用了旧制品中不存在的特征「{old_name}」')
        j = old_index[old_name]
        require(not covered[j], f'旧特征「{old_name}」的关系重复提供')
        offset = number(entry.get('offset', 0.0), f'「{old_name}」常数偏移')

        raw_terms = entry.get('terms')
        if raw_terms is None and isinstance(entry.get('coeffs'), dict):
            raw_terms = [{'new': k, 'coef': v} for k, v in entry['coeffs'].items()]
        elif raw_terms is None and 'new' in entry:
            raw_terms = [{'new': entry['new'], 'coef': entry.get('coef', 1.0)}]
        elif raw_terms is None:
            raw_terms = []
        require(isinstance(raw_terms, list), f'「{old_name}」的关系项须为列表')

        terms = []
        seen_new = set()
        for term in raw_terms:
            require(isinstance(term, dict), f'「{old_name}」的关系项须为对象')
            require(isinstance(term.get('new'), str), '关系项缺少新特征名')
            new_name = name(term['new'])
            require(new_name in new_index,
                    f'关系「{old_name}」引用了新数据集中不存在的特征「{new_name}」')
            require(new_name not in seen_new,
                    f'关系「{old_name}」中新特征「{new_name}」重复')
            seen_new.add(new_name)
            coef = number(term.get('coef', 1.0), f'「{old_name}→{new_name}」系数')
            k = new_index[new_name]
            a[j][k] = coef
            terms.append({'new': new_name, 'coef': coef})
        c[j] = offset
        covered[j] = True
        normalized.append({'old': old_name, 'offset': offset,
                           'terms': sorted(terms, key=lambda t: new_index[t['new']])})

    normalized.sort(key=lambda e: old_index[e['old']])
    return {'A': a, 'c': c, 'covered': covered, 'entries': normalized,
            'direction': 'old_j = offset_j + sum_k A[j][k] * new_k'}


# ---------------------------------------------------------------------------
# 数值小工具（仅标准库）
# ---------------------------------------------------------------------------

def error_metrics(diffs):
    """对一组误差（预测差或预测-目标）给出 n/MSE/MAE/最大绝对误差。"""
    n = len(diffs)
    if n == 0:
        return None
    return {'n': n,
            'mse': math.fsum(d * d for d in diffs) / n,
            'mae': math.fsum(abs(d) for d in diffs) / n,
            'max_abs': max(abs(d) for d in diffs)}


def _solve_linear(matrix, rhs):
    """高斯消元（部分主元）解 A x = rhs；奇异返回 None。"""
    d = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(d)]
    scale = max((abs(aug[i][j]) for i in range(d) for j in range(d)), default=0.0)
    pivot_tol = 1e-12 * max(1.0, scale)
    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= pivot_tol:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        for r in range(col + 1, d):
            factor = aug[r][col] / piv
            if factor:
                for k in range(col, d + 1):
                    aug[r][k] -= factor * aug[col][k]
    beta = [0.0] * d
    for i in range(d - 1, -1, -1):
        rest = math.fsum(aug[i][k] * beta[k] for k in range(i + 1, d))
        beta[i] = (aug[i][d] - rest) / aug[i][i]
    return beta


def ols_affine(x_rows, targets):
    """最小二乘仿射拟合 t ≈ beta0 + Σ beta_{k+1} x_k。

    正规方程 + 部分主元消元；秩亏损时以相对岭参数兜底并标记 regularized。
    返回 (beta, info)；样本不足或数值不可表示时返回 (None, reason)。
    """
    n = len(x_rows)
    d = len(x_rows[0]) if x_rows else 0
    if n < d:
        return None, {'rows': n, 'params': d, 'regularized': False,
                      'reason': f'配对训练行 {n} 少于仿射参数 {d}，无法唯一拟合'}
    xtx = [[math.fsum(x_rows[i][a] * x_rows[i][b] for i in range(n))
            for b in range(d)] for a in range(d)]
    xty = [math.fsum(x_rows[i][a] * targets[i] for i in range(n)) for a in range(d)]
    beta = _solve_linear(xtx, xty)
    regularized = False
    if beta is None:
        lam = 1e-9 * max(1.0, max(abs(xtx[a][a]) for a in range(d)))
        for a in range(d):
            xtx[a][a] += lam
        beta = _solve_linear(xtx, xty)
        regularized = True
    if beta is None or not all(math.isfinite(v) for v in beta):
        return None, {'rows': n, 'params': d, 'regularized': regularized,
                      'reason': '最小二乘拟合数值奇异或溢出，无法给出近似'}
    return beta, {'rows': n, 'params': d, 'regularized': regularized, 'reason': None}


# ---------------------------------------------------------------------------
# 分析：纯计算，不写状态
# ---------------------------------------------------------------------------

def _target_metrics(model, rows):
    diffs = [predict(model['weights'], model['bias'], r['x']) - r['y'] for r in rows]
    return {'all': error_metrics(diffs),
            'train': error_metrics([d for d, r in zip(diffs, rows) if r['split'] == 'train']),
            'holdout': error_metrics([d for d, r in zip(diffs, rows) if r['split'] == 'holdout'])}


def _preservation_metrics(model, pairs, old_model):
    diffs_all, diffs_train, diffs_hold = [], [], []
    for new_row, old_row in pairs:
        old_pred = predict(old_model['weights'], old_model['bias'], old_row['x'])
        new_pred = predict(model['weights'], model['bias'], new_row['x'])
        d = new_pred - old_pred
        diffs_all.append(d)
        (diffs_train if new_row['split'] == 'train' else diffs_hold).append(d)
    return {'all': error_metrics(diffs_all),
            'train': error_metrics(diffs_train),
            'holdout': error_metrics(diffs_hold)}


def _cap_value(metrics_pack, metric):
    """从指标包取上限口径对应的留出值；返回 (value, basis) 以便审计。"""
    if metric == 'target_mse':
        hold = metrics_pack['target']['holdout']
        return (hold['mse'] if hold else None), 'new_holdout_target_mse'
    hold = metrics_pack['preservation']['holdout'] if metrics_pack['preservation'] else None
    if hold is None:
        # 没有配对留出行时，保持误差无法实测，退回新留出目标 MSE 并显式标注。
        th = metrics_pack['target']['holdout']
        return (th['mse'] if th else None), 'new_holdout_target_mse_fallback'
    if metric == 'mse':
        return hold['mse'], 'paired_holdout_prediction_diff_mse'
    return hold['max_abs'], 'paired_holdout_prediction_diff_max_abs'


def analyze(state, body):
    """生成跨契约迁移方案（不修改状态）。"""
    old_artifact = find_artifact(state, body.get('artifact'))
    old_id = old_artifact['id']
    new_id = body.get('dataset')
    require(isinstance(new_id, str) and new_id in state['datasets'], '新数据集不存在')
    new_data = state['datasets'][new_id]
    old_ds_id = old_artifact['dataset']
    require(old_ds_id in state['datasets'],
            '旧制品绑定的旧数据集已不在状态中，无法核对旧特征契约')
    old_data = state['datasets'][old_ds_id]
    old_names = old_data['features']
    new_names = new_data['features']
    old_model = old_artifact['model']
    require(len(old_model['weights']) == len(old_names), '旧制品权重宽度与旧特征数不一致')

    matrix_entries = _entry_from_matrix(body, old_names, new_names)
    contract = normalize_relations(
        matrix_entries if matrix_entries is not None else body.get('relations'),
        old_names, new_names)
    a_mat, c_vec, covered = contract['A'], contract['c'], contract['covered']

    tolerance = body.get('tolerance', None)
    if tolerance is not None:
        require(isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
                and math.isfinite(tolerance) and tolerance >= 0.0,
                '留出误差上限须为非负有限数值')
        tolerance = float(tolerance)
    cap_metric = body.get('cap_metric', 'mse') or 'mse'
    require(isinstance(cap_metric, str) and cap_metric in CAP_METRICS,
            f"上限口径须为 {'/'.join(CAP_METRICS)} 之一")

    ow, ob = old_model['weights'], old_model['bias']
    q = len(new_names)
    p = len(old_names)

    # ---- 代数迁移：w' = A^T w, b' = b + c^T w（缺失行按零处理） ----
    mapped_weights = [math.fsum(ow[j] * a_mat[j][k] for j in range(p)) for k in range(q)]
    mapped_bias = ob + math.fsum(ow[j] * c_vec[j] for j in range(p))
    mapped_model = {'weights': mapped_weights, 'bias': mapped_bias}
    require(all(math.isfinite(v) for v in [*mapped_weights, mapped_bias]),
            '契约迁移结果溢出，无法表示')
    complete = all(covered)
    exact_model = mapped_model if complete else None

    # ---- 覆盖情况与不可确定旧贡献 ----
    covered_report, missing_report = [], []
    for j, old_name in enumerate(old_names):
        if covered[j]:
            new_terms = [{'new': new_names[k], 'coefficient': ow[j] * a_mat[j][k]}
                         for k in range(q) if a_mat[j][k] != 0.0]
            covered_report.append({
                'old': old_name, 'old_weight': ow[j], 'offset': c_vec[j],
                'terms': contract['entries'][[e['old'] for e in contract['entries']].index(old_name)]['terms'],
                'bias_term': ow[j] * c_vec[j],
                'moved_new_weights': new_terms})
        else:
            missing_report.append({
                'old': old_name, 'old_index': j, 'old_weight': ow[j],
                'expression': f'{ow[j]:.12g} * 旧特征「{old_name}」',
                'why': '操作者未提供该旧特征到新特征的线性关系，其贡献无法在新坐标中确定'})

    derivation_steps = []
    for k, new_name in enumerate(new_names):
        sources = []
        for j in range(p):
            if a_mat[j][k] != 0.0:
                sources.append({'old': old_names[j], 'old_weight': ow[j],
                                'coef': a_mat[j][k],
                                'contribution': ow[j] * a_mat[j][k]})
        derivation_steps.append({'new': new_name, 'new_weight': mapped_weights[k], 'sources': sources})
    bias_derivation = {
        'old_bias': ob,
        'offset_terms': [{'old': old_names[j], 'old_weight': ow[j], 'offset': c_vec[j],
                          'term': ow[j] * c_vec[j]} for j in range(p) if c_vec[j] != 0.0],
        'new_bias': mapped_bias}

    # ---- 按行身份配对新旧行（同 id） ----
    old_by_id = {r['id']: r for r in old_data['rows']}
    pairs = [(nr, old_by_id[nr['id']]) for nr in new_data['rows'] if nr['id'] in old_by_id]
    pair_holdout = sum(1 for nr, _ in pairs if nr['split'] == 'holdout')
    pair_train = len(pairs) - pair_holdout

    # ---- 契约本身在配对数据上的残差（关系是否在实际输入上成立） ----
    relation_residual = []
    for j, old_name in enumerate(old_names):
        if not covered[j]:
            continue
        diffs = []
        for nr, orow in pairs:
            recon = c_vec[j] + math.fsum(a_mat[j][k] * nr['x'][k] for k in range(q))
            diffs.append(orow['x'][j] - recon)
        m = error_metrics(diffs)
        relation_residual.append({'old': old_name, **(m or {'n': 0, 'mse': None, 'mae': None, 'max_abs': None})})

    # ---- 候选近似 ----
    new_train = partition(new_data, 'train')
    new_holdout = partition(new_data, 'holdout')
    candidates = []

    def add_candidate(cid, strategy, model, available=True, reason=None, fit_info=None):
        if model is None:
            pack = {'model': None, 'preservation': None, 'target': None}
        else:
            pack = {'model': model,
                    'preservation': (_preservation_metrics(model, pairs, old_model) if pairs else None),
                    'target': _target_metrics(model, new_data['rows'])}
        cap_value = None
        cap_basis = None
        within = None
        if tolerance is not None and available:
            cap_value, cap_basis = _cap_value(pack, cap_metric)
            if cap_value is not None:
                within = cap_value <= tolerance + 1e-12 * max(1.0, abs(tolerance))
        candidates.append({'id': cid, 'strategy': strategy, 'label': STRATEGY_LABELS.get(cid, strategy),
                           'available': available, 'unavailable_reason': reason,
                           'fit': fit_info, 'model': model,
                           'preservation': pack['preservation'], 'target_mse': pack['target'],
                           'cap': {'metric': cap_metric, 'limit': tolerance, 'value': cap_value,
                                   'basis': cap_basis, 'within': within}})

    if complete:
        add_candidate('exact', 'exact', exact_model)
    add_candidate('drop', 'drop', mapped_model)

    fit_model = None
    fit_info = None
    if not complete and pairs:
        train_pairs = [(nr, orow) for nr, orow in pairs if nr['split'] == 'train']
        if train_pairs:
            x_rows = [[1.0, *nr['x']] for nr, _ in train_pairs]
            targets = []
            for nr, orow in train_pairs:
                targets.append(predict(old_model['weights'], old_model['bias'], orow['x'])
                               - predict(mapped_model['weights'], mapped_model['bias'], nr['x']))
            beta, info = ols_affine(x_rows, targets)
            fit_info = info
            if beta is not None:
                fit_model = {'weights': [mapped_weights[k] + beta[k + 1] for k in range(q)],
                             'bias': mapped_bias + beta[0]}
                if all(math.isfinite(v) for v in [*fit_model['weights'], fit_model['bias']]):
                    resid = [predict(fit_model['weights'], fit_model['bias'], nr['x'])
                             - predict(old_model['weights'], old_model['bias'], orow['x'])
                             for nr, orow in train_pairs]
                    fit_info = {**info, 'train_preservation': error_metrics(resid)}
                else:
                    fit_model = None
                    fit_info = {**info, 'reason': '补全模型数值溢出'}
    if fit_model is not None:
        add_candidate('fit_train', 'fit_train', fit_model, fit_info=fit_info)
    else:
        reason = (fit_info or {}).get('reason') if fit_info else '缺少按行身份配对的训练行'
        add_candidate('fit_train', 'fit_train', None, available=False, reason=reason, fit_info=fit_info)

    # ---- 旧制品在旧留出上的参照误差 ----
    old_holdout = partition(old_data, 'holdout')
    old_target = _target_metrics(old_model, old_holdout)

    plan_id = fingerprint({'artifact': old_id, 'dataset': new_id,
                           'contract': contract['entries'], 'A': a_mat, 'c': c_vec})

    if complete:
        choices = ['exact']
        if tolerance is None or candidates[0]['cap']['within']:
            recommended = 'exact'
        else:
            recommended = 'reject'
        guide = ('契约覆盖全部旧特征且代数可精确保持；请选择 decision=exact 生成新制品。'
                 if recommended == 'exact' else
                 '契约虽完整，但配对核验误差超出给定上限，请核对关系或拒绝。')
    else:
        viable = [c['id'] for c in candidates
                  if c['available'] and (tolerance is None or c['cap']['within'])]
        choices = ['drop', 'fit_train', 'reject']
        if tolerance is not None and not viable:
            recommended = 'reject'
            guide = (f'有 {len(missing_report)} 个旧贡献不可确定，且所有候选在口径 '
                     f'{cap_metric} 下均超出上限 {tolerance:g}；应拒绝或放宽上限/补充关系。')
        elif 'fit_train' in viable:
            recommended = 'fit_train'
            guide = ('关系不完整：缺失 ' + '、'.join(m['old'] for m in missing_report)
                     + ' 的贡献；配对训练最小二乘补全在留出上限内，可显式选择 decision=fit。')
        elif 'drop' in viable:
            recommended = 'drop'
            guide = ('关系不完整：缺失 ' + '、'.join(m['old'] for m in missing_report)
                     + ' 的贡献；零贡献丢弃近似在留出上限内，可显式选择 decision=drop。')
        else:
            recommended = 'drop'
            guide = ('关系不完整：缺失 ' + '、'.join(m['old'] for m in missing_report)
                     + ' 的贡献；请比较候选实测误差后显式选择近似或拒绝。')

    return {
        'plan_id': plan_id,
        'source': {'artifact': old_id, 'dataset': old_ds_id, 'features': old_names,
                   'round': old_artifact.get('round'), 'kind': old_artifact.get('kind', 'standard'),
                   'model': old_model, 'holdout_target_mse': old_target['holdout']},
        'target': {'dataset': new_id, 'features': new_names,
                   'train_rows': len(new_train), 'holdout_rows': len(new_holdout)},
        'contract': contract,
        'coverage': {'complete': complete, 'covered': covered_report, 'missing': missing_report},
        'transfer': {'mapped_model': mapped_model,
                     'exact_model': exact_model,
                     'derivation_steps': derivation_steps,
                     'bias_derivation': bias_derivation,
                     'formula': "y_new = b_old + Σ_j w_old_j * (c_j + Σ_k A[j][k] * x_new_k)"},
        'pairs': {'matched': len(pairs), 'train': pair_train, 'holdout': pair_holdout,
                  'note': '按样本行身份 id 配对；误差按新数据集分区分组'},
        'verification': {'relation_residual': relation_residual},
        'candidates': candidates,
        'cap': ({'metric': cap_metric, 'limit': tolerance} if tolerance is not None else None),
        'decision_guide': {'choices': choices, 'recommended': recommended, 'message': guide},
    }


def plan_action(state, body):
    """HTTP action ``contract_plan``：只读分析。"""
    return analyze(state, body)


# ---------------------------------------------------------------------------
# 执行：显式决策 + 上限闸门 + 制品落库
# ---------------------------------------------------------------------------

def _resolve_choice(body, plan):
    raw = body.get('decision', body.get('choice', 'plan'))
    require(isinstance(raw, str), 'decision 须为字符串')
    choice = CHOICE_ALIASES.get(raw.strip().lower())
    require(choice is not None,
            'decision 须为 plan/exact/drop/fit/reject 之一')
    if choice == 'recommended':
        choice = plan['decision_guide']['recommended']
    return choice


def _record_decision(state, record, kind):
    records = state.setdefault('contract_decisions', [])
    record = {'seq': len(records) + 1, 'clock': state['clock'], **record}
    records.append(record)
    if kind == 'reject':
        append(state, 'contract_rejected', None,
               source=record.get('source_artifact'), dataset=record.get('dataset'),
               reason=record.get('reason', ''))
    else:
        append(state, 'warmstarted', None, artifact=record.get('artifact'),
               source=record.get('source_artifact'), dataset=record.get('dataset'),
               strategy=record.get('strategy'))
    return record


def warmstart(state, body):
    """跨契约热启动入口：先分析，再按操作者显式决策落库或拒绝。"""
    plan = analyze(state, body)
    choice = _resolve_choice(body, plan)

    if choice == 'plan':
        return plan

    if choice == 'exact' and not plan['coverage']['complete']:
        raise DomainError('契约未覆盖全部旧特征，无法精确保持；请改用 decision=drop/fit 选择近似，或 decision=reject 拒绝')

    old_id = plan['source']['artifact']
    new_id = plan['target']['dataset']
    tol = plan['cap']['limit'] if plan['cap'] else None
    metric = plan['cap']['metric'] if plan['cap'] else body.get('cap_metric', 'mse')

    if choice == 'reject':
        summary = [{'id': c['id'], 'available': c['available'],
                    'cap_value': c['cap']['value'] if c['cap'] else None,
                    'within': c['cap']['within'] if c['cap'] else None}
                   for c in plan['candidates']]
        reason = body.get('reason', '')
        require(reason is None or isinstance(reason, str), '拒绝理由须为字符串')
        record = _record_decision(state, {
            'decision': 'reject', 'source_artifact': old_id, 'dataset': new_id,
            'tolerance': tol, 'cap_metric': metric, 'reason': str(reason)[:200],
            'candidates': summary, 'plan_id': plan['plan_id']}, 'reject')
        return {'decision': 'rejected', 'record': record, 'analysis': plan}

    wanted = {'exact': 'exact', 'drop': 'drop', 'fit_train': 'fit_train'}[choice]
    candidate = next((c for c in plan['candidates'] if c['id'] == wanted), None)
    require(candidate is not None, '所选近似方案不存在')
    require(candidate['available'],
            f"方案「{candidate['label']}」不可用：{candidate.get('unavailable_reason') or '未知原因'}")

    if tol is not None:
        cap = candidate['cap']
        value = cap['value']
        require(value is not None, '缺少配对留出行，无法按保持误差口径核验上限；请改用 cap_metric=target_mse')
        require(cap['within'],
                f"方案「{candidate['label']}」的留出{metric}实测 {value:.6g} 超过给定上限 "
                f"{tol:.6g}；请放宽上限、改选其他候选，或提交 decision=reject 拒绝本次热启动")

    rounds = body.get('rounds')
    if rounds is None:
        rounds = plan['source'].get('round') or state['artifacts'][old_id]['plan']['rounds']
    rounds = integer(rounds, 1, 100, '后继运行轮次')

    chosen_model = candidate['model']
    plan_identity = {'dataset': new_id, 'rounds': rounds,
                     'rate': state['artifacts'][old_id]['plan']['rate'],
                     'shard_size': state['artifacts'][old_id]['plan']['shard_size']}
    plan_identity['id'] = fingerprint(plan_identity)
    payload = {
        'kind': 'contract-warmstart',
        'dataset': new_id,
        'round': 0,
        'plan': plan_identity,
        'model': chosen_model,
        'source_artifact': old_id,
        'source_dataset': plan['source']['dataset'],
        'transfer_strategy': choice,
        'contract': plan['contract'],
        'coverage': {'complete': plan['coverage']['complete'],
                     'covered': plan['coverage']['covered'],
                     'missing': plan['coverage']['missing']},
        'derivation': {'formula': plan['transfer']['formula'],
                       'steps': plan['transfer']['derivation_steps'],
                       'bias': plan['transfer']['bias_derivation']},
        'verification': {
            'relation_residual': plan['verification']['relation_residual'],
            'preservation': {c['id']: c['preservation'] for c in plan['candidates']},
            'target_mse': {c['id']: c['target_mse'] for c in plan['candidates']}},
        'cap': plan['cap'],
        'decision': {'strategy': choice, 'tolerance': tol, 'cap_metric': metric,
                     'measured': candidate['cap']['value'] if candidate['cap'] else None},
    }
    key = fingerprint(payload)
    existing = state['artifacts'].get(key)
    if existing is not None:
        return {'decision': choice, 'idempotent': True, 'artifact': existing, 'analysis': plan}

    artifact = {'id': key, **payload}
    state['artifacts'][key] = artifact
    _record_decision(state, {
        'decision': 'accept', 'strategy': choice, 'artifact': key,
        'source_artifact': old_id, 'dataset': new_id,
        'tolerance': tol, 'cap_metric': metric,
        'measured': candidate['cap']['value'] if candidate['cap'] else None,
        'plan_id': plan['plan_id']}, 'accept')
    return {'decision': choice, 'artifact': artifact, 'analysis': plan}
