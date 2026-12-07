"""逐样本梯度范数裁剪与裁剪证据。

裁剪把每个训练样本自己的梯度（权重分量与偏置分量拼接成同一个向量）
按总范数缩放，随后才做全轮样本平均归约。片长只决定提交分片的边界，
不改变逐样本裁剪后再合并的全轮结果。

证据只持久化预算内的逐行明细（默认按裁剪前范数降序保留最有代表性的行），
完整的裁剪行数、前后范数范围始终保留；任意样本都可用 :func:`recompute`
按轮次固定权重与原始行数据复算实际裁剪。
"""
import math

from .errors import require
from .identity import fingerprint
from .model import predict
from .datasets import partition

CLIP_NORM_KEYS = (
    'clip_norm', 'max_norm', 'clip_max_norm', 'gradient_clip_norm',
    'grad_clip', 'gradient_clip', 'clip_value', 'clip',
)
EVIDENCE_LIMIT_KEYS = (
    'evidence_limit', 'evidence_rows', 'evidence_max_rows',
    'evidence_row_limit', 'evidence_budget', 'max_evidence_rows',
    'evidence_count',
)
CONFIG_KEYS = ('clipping', 'clip_policy', 'clip_config', 'clip_options', 'clip')


def _first_present(source, keys):
    for key in keys:
        if key in source and source[key] is not None and source[key] != '':
            return source[key]
    return None


def parse_policy(body):
    """从建计划请求中解析裁剪策略；未启用时返回 None。

    除规范字段 ``clip_norm`` / ``evidence_limit`` 外，兼容常见别名与
    嵌套 ``clipping`` 配置，便于不同调用方接入。
    """
    cfg = {}
    for key in CONFIG_KEYS:
        nested = body.get(key)
        if isinstance(nested, dict):
            cfg.update(nested)
    raw_cap = None
    for key in CLIP_NORM_KEYS:
        value = body.get(key)
        if isinstance(value, dict):
            continue  # 嵌套配置对象由 cfg 处理，不能当作标量阈值
        if value is not None and value != '':
            raw_cap = value
            break
    if raw_cap is None:
        raw_cap = _first_present(cfg, CLIP_NORM_KEYS)
    if raw_cap is None or raw_cap == 0 or raw_cap == 0.0:
        return None
    require(isinstance(raw_cap, (int, float)) and not isinstance(raw_cap, bool)
            and math.isfinite(raw_cap) and 0 < raw_cap <= 1e15,
            '裁剪范数上限须为大于零的有限数值')
    cap = float(raw_cap)

    raw_budget = _first_present(body, EVIDENCE_LIMIT_KEYS)
    if raw_budget is None:
        raw_budget = _first_present(cfg, EVIDENCE_LIMIT_KEYS)
    budget = None
    if raw_budget is not None:
        if isinstance(raw_budget, float) and raw_budget.is_integer():
            raw_budget = int(raw_budget)
        require(type(raw_budget) is int and 1 <= raw_budget <= 1000,
                '证据行数预算须为 1 至 1000 的整数')
        budget = raw_budget
    return {'clip_norm': cap, 'evidence_limit': budget}


def policy_of_plan(plan):
    """读取已持久化计划上的规范裁剪策略；旧计划返回 None。"""
    cap = plan.get('clip_norm')
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        return None
    budget = plan.get('evidence_limit')
    if budget is not None:
        if isinstance(budget, float) and budget.is_integer():
            budget = int(budget)
        if not (type(budget) is int and 1 <= budget <= 1000):
            budget = None
    return {'clip_norm': float(cap), 'evidence_limit': budget}


def vector_norm(weight, bias):
    """权重梯度与偏置梯度视为同一向量时的欧氏范数。"""
    return math.sqrt(math.fsum([*(v * v for v in weight), bias * bias]))


def sample_gradient(model, row):
    """单个训练样本在固定权重下的梯度（平方损失，含 2 倍系数）。"""
    error = predict(model['weights'], model['bias'], row['x']) - row['y']
    weight = [2.0 * error * value for value in row['x']]
    bias = 2.0 * error
    norm = vector_norm(weight, bias)
    require(math.isfinite(norm), '样本梯度范数不可表示')
    return {'id': row['id'], 'weight': weight, 'bias': bias,
            'error': error, 'norm': norm}


def clip_sample(gradient, cap):
    """按合并向量范数裁剪单样本梯度，返回裁剪后分量与缩放证据。"""
    if gradient['norm'] > cap:
        scale = cap / gradient['norm']
        weight = [value * scale for value in gradient['weight']]
        bias = gradient['bias'] * scale
        after = vector_norm(weight, bias)
        return {'weight': weight, 'bias': bias, 'scale': scale,
                'clipped': True, 'norm_after': after}
    return {'weight': gradient['weight'], 'bias': gradient['bias'],
            'scale': 1.0, 'clipped': False, 'norm_after': gradient['norm']}


def _range(values):
    return {'min': min(values), 'max': max(values)} if values else None


def _record(row_id, shard_id, before, clipped):
    return {'id': row_id, 'shard': shard_id,
            'norm_before': before['norm'], 'norm_after': clipped['norm_after'],
            'scale': clipped['scale'], 'clipped': clipped['clipped']}


def round_clipping(run, data, raw_gradient):
    """对一轮的全部训练样本执行逐样本裁剪并合并全轮梯度、构造证据。

    ``raw_gradient`` 是既有片均值按样本数加权得到的未裁剪全轮梯度，
    仅用于保留损失与对照；裁剪路径的更新梯度来自裁剪后逐样本向量的等权平均。
    """
    policy = policy_of_plan(run['plan'])
    require(policy is not None, '该计划未启用逐样本裁剪')
    cap = policy['clip_norm']
    budget = policy['evidence_limit']

    rows = partition(data, 'train')
    require(rows, '训练分区为空')
    shard_of = {row_id: shard['id']
                for shard in run['shards'] for row_id in shard['rows']}
    base_model = {'weights': list(run['model']['weights']),
                  'bias': run['model']['bias']}

    evaluated = []
    for row in rows:
        gradient = sample_gradient(base_model, row)
        clipped = clip_sample(gradient, cap)
        evaluated.append((row, gradient, clipped))

    total = len(evaluated)
    width = len(base_model['weights'])
    merged_weight = [
        math.fsum(clipped['weight'][j] for _, _, clipped in evaluated) / total
        for j in range(width)
    ]
    merged_bias = math.fsum(clipped['bias'] for _, _, clipped in evaluated) / total
    require(all(math.isfinite(v) for v in [*merged_weight, merged_bias]),
            '裁剪后全轮梯度不可表示')
    clipped_gradient = {
        'n': total,
        'weight': merged_weight,
        'bias': merged_bias,
        'loss': raw_gradient['loss'],
    }

    records = [_record(row['id'], shard_of.get(row['id']), gradient, clipped)
               for row, gradient, clipped in evaluated]
    clipped_records = [record for record in records if record['clipped']]
    before_all = [record['norm_before'] for record in records]
    after_all = [record['norm_after'] for record in records]
    before_clipped = [record['norm_before'] for record in clipped_records]
    after_clipped = [record['norm_after'] for record in clipped_records]

    ranked = sorted(records, key=lambda item: (-item['norm_before'], item['id']))
    truncated = budget is not None and len(ranked) > budget
    saved = ranked[:budget] if budget is not None else ranked

    evidence = {
        'id': 'clip-' + fingerprint({
            'run': run['id'], 'round': run['round'], 'cap': cap,
            'base_model': base_model,
        })[:16],
        'run': run['id'],
        'round': run['round'],
        'dataset': run['plan']['dataset'],
        'policy': policy,
        'clip_norm': cap,
        'evidence_budget': budget,
        'base_model': base_model,
        'total': total,
        'clipped_count': len(clipped_records),
        'evidence_saved': len(saved),
        'truncated': truncated,
        'clipped_evidence_truncated': budget is not None
        and len(clipped_records) > budget,
        'norm_before': _range(before_all),
        'norm_after': _range(after_all),
        'clipped_norm_before': _range(before_clipped),
        'clipped_norm_after': _range(after_clipped),
        'rows': saved,
        'raw_gradient': raw_gradient,
        'clipped_gradient': clipped_gradient,
    }
    return {'gradient': clipped_gradient, 'evidence': evidence}


def _find_evidence(state, body):
    registry = state.get('clip_evidence', {})
    evidence_id = body.get('evidence')
    if evidence_id:
        evidence = next((item for item in registry.values()
                         if item.get('id') == evidence_id), None)
        require(evidence is not None, '裁剪证据不存在')
        return evidence
    run_id = body.get('run')
    require(run_id in state['runs'], '运行不存在')
    run = state['runs'][run_id]
    round_number = body.get('round')
    if round_number is None or round_number == '':
        round_number = run['completed']
    if isinstance(round_number, float) and round_number.is_integer():
        round_number = int(round_number)
    require(type(round_number) is int and round_number >= 1, '轮次须为正整数')
    evidence = registry.get(f'{run_id}#{round_number}')
    require(evidence is not None, '该轮次没有裁剪证据')
    return evidence


def recompute(state, body):
    """对任意指定样本按其轮次固定权重复算实际裁剪，不受证据预算限制。"""
    require(isinstance(body, dict), '请求必须为对象')
    evidence = _find_evidence(state, body)
    sample_id = body.get('sample', body.get('sample_id', body.get('row', body.get('id'))))
    require(isinstance(sample_id, str) and sample_id.strip(), '须指定可追溯样本标识')
    sample_id = sample_id.strip()
    data = state['datasets'][evidence['dataset']]
    row = next((item for item in data['rows'] if item['id'] == sample_id), None)
    require(row is not None, '样本标识不存在')

    cap = evidence['policy']['clip_norm']
    gradient = sample_gradient(evidence['base_model'], row)
    clipped = clip_sample(gradient, cap)
    return {
        'evidence': evidence['id'],
        'run': evidence['run'],
        'round': evidence['round'],
        'dataset': evidence['dataset'],
        'sample': sample_id,
        'policy': evidence['policy'],
        'combined_vector': 'weight+bias',
        'norm_before': gradient['norm'],
        'norm_after': clipped['norm_after'],
        'scale': clipped['scale'],
        'clipped': clipped['clipped'],
        'gradient_before': {'weight': gradient['weight'], 'bias': gradient['bias']},
        'gradient_after': {'weight': clipped['weight'], 'bias': clipped['bias']},
        'vector_before': [*gradient['weight'], gradient['bias']],
        'vector_after': [*clipped['weight'], clipped['bias']],
    }
