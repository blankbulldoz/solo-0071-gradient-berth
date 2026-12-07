import copy
from .identity import canonical, fingerprint
from .runs import get
from .errors import require
from .events import append


# ---------------------------------------------------------------------------
# 制品：轮次边界制品（原语义）与轮中续算制品（进程切换扩展）。
#
# 原制品只允许轮次边界保存。计划内进程切换时，一轮中已有若干片提交了有效
# 梯度；轮中制品把“轮初权重 + 该轮完整行集合计划 + 预算内可原样复用的片
# 梯度”固定下来，恢复入口据此建立新运行：已保存片直接标记完成并保留梯度，
# 其余片（已提交但因预算未嵌入、仍在领取、待发）全部回到待发并重算。
# ---------------------------------------------------------------------------

BUDGET_KEYS = (
    'budget', 'budget_bytes', 'result_budget', 'result_size_budget',
    'shard_result_budget', 'max_result_bytes', 'max_result_size',
    'result_limit', 'size_budget',
)

PARTIAL_MODES = {
    'partial', 'checkpoint', 'mid-round', 'mid_round',
    'interrupted', 'partial-round', 'partial_round',
}

BUDGET_MAX = 100_000_000


def result_bytes(result):
    """片梯度结果按服务规范序列化后的字节数，即它在制品中的实际占用。"""
    return len(canonical(result).encode('utf-8'))


def parse_budget(body):
    """读取操作者给出的片结果总大小预算（规范 JSON 字节）。"""
    for key in BUDGET_KEYS:
        if key in body and body[key] is not None:
            value = body[key]
            require(type(value) is int and not isinstance(value, bool),
                    f'{key} 须为整数（片结果字节预算）')
            require(0 <= value <= BUDGET_MAX,
                    f'片结果大小预算须在 0 至 {BUDGET_MAX} 之间')
            return value
    return None


def partial_requested(body):
    """判断本次保存是否为显式的轮中续算制品请求。

    不带任何续算标记时维持原轮次边界语义（examples.walk 依赖轮中普通保存被
    拒绝）。给出 budget 本身即表示要按预算保存轮中片结果。
    """
    if body.get('partial') is True or body.get('checkpoint') is True \
            or body.get('mid_round') is True or body.get('interrupted') is True \
            or body.get('save_partial') is True or body.get('partial_checkpoint') is True \
            or body.get('mid_round_checkpoint') is True or body.get('interrupt') is True:
        return True
    mode = body.get('mode')
    if isinstance(mode, str) and mode.strip().lower() in PARTIAL_MODES:
        return True
    return parse_budget(body) is not None


def select_shard_results(shards, budget):
    """在预算内选择要嵌入轮中制品的已提交片结果。

    目标是恢复后最少重算：同一运行的模型宽度固定，每片结果的字节成本相近，
    而省去的重算量正比于片样本数 ``n``。因此按 ``n / 结果字节数`` 降序贪心
    纳入，同效率按分片号确定性排序；单片结果超过预算（或剩余预算）时跳过并
    留给恢复后重算。预算为 None 时保留全部已提交结果。

    返回 ``(selected, used_bytes, sized)``：selected 为 ``{分片id: 结果副本}``。
    """
    candidates = []
    sized = {}
    for shard in shards:
        if shard['status'] == 'done' and shard.get('result') is not None:
            size = result_bytes(shard['result'])
            sized[shard['id']] = size
            candidates.append(shard)
    if budget is None:
        selected = {shard['id']: copy.deepcopy(shard['result']) for shard in candidates}
        return selected, sum(sized.values()), sized
    ordered = sorted(
        candidates,
        key=lambda shard: (-(shard['result']['n'] / sized[shard['id']]), shard['id']),
    )
    selected = {}
    used = 0
    for shard in ordered:
        size = sized[shard['id']]
        if size <= budget - used:
            selected[shard['id']] = copy.deepcopy(shard['result'])
            used += size
    return selected, used, sized


def save(state, body):
    if partial_requested(body):
        return save_partial(state, body)
    run = get(state, body.get('run') or body.get('run_id'))
    require(all(s['status']=='waiting' and s['attempt']==0 for s in run['shards']),'制品须在轮次边界生成')
    payload={'dataset':run['plan']['dataset'],'round':run['completed'],'plan':run['plan'],'model':run['model']}
    key=fingerprint(payload)
    if key not in state['artifacts']:
        state['artifacts'][key]={'id':key,**payload}
        append(state,'saved',run['id'],artifact=key)
    return state['artifacts'][key]


def save_partial(state, body):
    """保存轮中可恢复制品：固定轮初权重、轮次行计划与预算内有效梯度。

    该操作只读运行状态，不修改原运行的分片、领取或状态——旧运行是否继续由
    操作者决定，其迟到提交仍按原领取身份校验。
    """
    run = get(state, body.get('run') or body.get('run_id'))
    require(run['status'] in ('running', 'paused'), '运行已结束，请保存轮次边界制品')
    require(bool(run['shards']), '当前轮次没有分片，无法保存轮中制品')
    budget = parse_budget(body)
    selected, used, sized = select_shard_results(run['shards'], budget)
    round_no = run['round']

    entries = []
    saved_ids, recompute_ids, pending_ids = [], [], []
    for shard in run['shards']:
        sid = shard['id']
        if sid in selected:
            preservation = 'saved'
            saved_ids.append(sid)
        elif shard['status'] == 'done':
            # 已获得有效梯度，但因预算（单片过大或总量不足）未嵌入制品。
            preservation = 'recompute'
            recompute_ids.append(sid)
        else:
            # 仍在领取或待发：旧领取不被新运行继承。
            preservation = 'pending'
            pending_ids.append(sid)
        entry = {
            'id': sid,
            'rows': list(shard['rows']),
            'samples': len(shard['rows']),
            'status_at_save': shard['status'],
            'attempt_at_save': shard['attempt'],
            'preservation': preservation,
            'result_bytes': sized.get(sid),
        }
        if preservation == 'saved':
            entry['result'] = selected[sid]
        if shard['status'] == 'leased' and shard.get('lease'):
            entry['lease_at_save'] = dict(shard['lease'])
        entries.append(entry)

    partial = {
        'kind': 'partial_round',
        'round': round_no,
        'completed_rounds': run['completed'],
        'dataset': run['plan']['dataset'],
        'shard_size': run['plan']['shard_size'],
        'budget': budget,
        'budget_unit': 'canonical_json_bytes',
        'used_bytes': used,
        'saved_shards': saved_ids,
        'recompute_shards': recompute_ids,
        'pending_shards': pending_ids,
        'shards': entries,
        'semantics': 'saved 片梯度按本轮轮初权重计算并原样复用；recompute/pending 片恢复后按相同行集合与轮初权重重算',
    }
    payload = {
        'dataset': run['plan']['dataset'],
        # 保持制品既有约定：round 为已完成轮数；轮中制品的进行轮号在 partial.round。
        'round': run['completed'],
        'plan': run['plan'],
        # 轮初权重：本轮尚未归约更新，run['model'] 即该轮所有片的计算权重。
        'model': copy.deepcopy(run['model']),
        'kind': 'partial_round',
        'partial': partial,
        # 根级摘要别名，便于调用方直接区分已保存与尚需计算的片。
        'resume_round': round_no,
        'budget': budget,
        'saved_shards': saved_ids,
        'recompute_shards': recompute_ids,
        'pending_shards': pending_ids,
        'source_run': run['id'],
    }
    key = fingerprint(payload)
    if key not in state['artifacts']:
        state['artifacts'][key] = {'id': key, **payload}
        append(state, 'saved', run['id'], artifact=key, mode='partial_round',
               round=round_no, saved=len(saved_ids), recompute=len(recompute_ids),
               pending=len(pending_ids), budget=budget, used_bytes=used)
    return state['artifacts'][key]


def find(state, key):
    require(key in state['artifacts'], '模型制品不存在')
    return state['artifacts'][key]
