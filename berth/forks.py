"""独立分叉试验（fork trial）。

从一个固定模型制品（共同起点）派生两支真实训练运行：
- 两支各自携带独立的学习率、片长、目标轮数计划（plan 内容寻址身份不同）；
- 两支都是 ``state['runs']`` 中的普通运行，必须经 claim/advance/submit/commit
  真实训练入口推进，状态、历史、制品各自保留；
- 共同起点通过 ``parent`` 与 fork 记录中的 ``base_artifact`` 血缘固定；
- 在双方完成相同“分叉后新增轮数”（= 相同训练样本遍历数，每轮遍历全部训练行一次）
  的轮次边界，保存双方检查点制品，并用同一批设备留出材料做配对统计。

配对统计见 :mod:`berth.paired`；本模块只负责装配、遍历配齐校验与报告持久化。
"""

from .errors import require
from .validation import name, number, integer
from .identity import fingerprint
from .events import append
from .runs import create as create_run
from .artifacts import find as find_artifact, save as save_artifact
from .evaluation import evaluate
from .datasets import partition, material_manifest
from . import paired


MIN_DROP_DEFAULT = 0.02
MAX_BRANCHES = 2


def _branch_spec(body, artifact_round, index):
    raw = body
    key = str(raw.get('key') or chr(ord('A') + index)).strip()
    require(len(key) <= 24 and key, '分支标识无效')
    label = name(raw.get('label') or f'分支{key}')
    rate = number(raw['rate'], f'分支{key}学习率')
    require(0 < rate <= 1, f'分支{key}学习率须大于零且不超过一')
    shard_size = integer(raw['shard_size'], 1, 1000, f'分支{key}片大小')
    if raw.get('rounds') is not None:
        target = integer(raw['rounds'], artifact_round + 1, 100, f'分支{key}目标轮次')
        added = target - artifact_round
    else:
        added = integer(raw.get('added_rounds'), 1, 100 - artifact_round, f'分支{key}分叉后目标轮数')
        target = artifact_round + added
    return {'key': key, 'label': label, 'rate': rate, 'shard_size': shard_size,
            'target_rounds': target, 'added_target': added}


def create_fork(state, body):
    artifact = find_artifact(state, body['artifact'])
    specs = body.get('branches')
    require(isinstance(specs, list) and len(specs) == MAX_BRANCHES, '分叉试验必须恰好配置两个分支')
    branches = []
    keys = set()
    for i, raw in enumerate(specs):
        require(isinstance(raw, dict), '分支配置必须为对象')
        spec = _branch_spec(raw, artifact['round'], i)
        require(spec['key'] not in keys, '两个分支的标识必须不同')
        keys.add(spec['key'])
        plan_body = {'dataset': artifact['dataset'], 'rounds': spec['target_rounds'],
                     'rate': spec['rate'], 'shard_size': spec['shard_size']}
        run = create_run(state, plan_body, checkpoint=artifact)
        append(state, 'forked', run['id'], fork_branch=spec['key'],
               base_artifact=artifact['id'], rate=spec['rate'], shard_size=spec['shard_size'])
        branches.append({**spec, 'run': run['id'], 'plan': run['plan']})
    fid = f'F{state["next_fork"]:04d}'
    state['next_fork'] += 1
    fork = {'id': fid, 'name': name(body.get('name') or f'分叉试验 {fid}'),
            'base_artifact': artifact['id'], 'dataset': artifact['dataset'],
            'base_round': artifact['round'], 'base_plan': artifact['plan'],
            'created_clock': state['clock'], 'branches': branches, 'reports': []}
    state['forks'][fid] = fork
    append(state, 'forked', fid, base_artifact=artifact['id'],
           runs=[b['run'] for b in branches], branch_keys=[b['key'] for b in branches])
    return fork


def get_fork(state, key):
    require(key in state.get('forks', {}), '分叉试验不存在')
    return state['forks'][key]


def check(state, body):
    fork = get_fork(state, body['fork'])
    at = integer(body.get('at', 1), 1, 100, '检查点（分叉后新增轮数）')
    material = body.get('material')
    require(isinstance(material, str) and material.strip(), '必须指定本次比较使用的留出材料')
    material = material.strip()
    min_drop = number(body.get('min_drop', MIN_DROP_DEFAULT), '业务门槛')
    require(0 < min_drop <= 1, '业务门槛须在 (0,1]')
    draws = integer(body.get('bootstrap_draws', 20000), 1, 200000, '自助次数')
    seed = integer(body.get('seed', 20261207), 1, 2**31 - 1, '随机种子')

    dataset = state['datasets'][fork['dataset']]
    manifest = material_manifest(dataset, material)
    require(manifest['n_rows'] > 0, f'留出材料 {material} 不存在或为空')

    # ---- 遍历配齐校验：双方必须都完成 base_round + at 个绝对轮 ----
    branch_state = []
    pairing_reasons = []
    for b in fork['branches']:
        run = state['runs'][b['run']]
        expected_completed = fork['base_round'] + at
        matched = run['completed'] == expected_completed
        branch_state.append({'key': b['key'], 'label': b['label'], 'run': run['id'],
                             'status': run['status'], 'completed': run['completed'],
                             'expected_completed': expected_completed,
                             'target_rounds': b['target_rounds'], 'added_target': b['added_target'],
                             'rate': b['rate'], 'shard_size': b['shard_size'], 'matched': matched})
        if not matched:
            pairing_reasons.append(
                f"分支 {b['key']}（{run['id']}）当前完成 {run['completed']} 轮，"
                f"检查点要求 {expected_completed} 轮（共同起点第 {fork['base_round']} 轮 + 新增 {at} 轮）；"
                '双方训练样本遍历数未配齐，不能比较')
    if pairing_reasons:
        # 未配齐：不落报告，返回结构化原因，由调用方决定如何记录
        return {'fork': fork['id'], 'at': at, 'material': material, 'paired': False,
                'reasons': pairing_reasons, 'branches': branch_state,
                'train_rows_per_round': len(partition(dataset, 'train')),
                'traversed_required': at * len(partition(dataset, 'train'))}

    train_n = len(partition(dataset, 'train'))
    # ---- 轮次边界保存双方检查点制品（走真实制品入口）----
    artifacts = {}
    evaluations = {}
    for bs, b in zip(branch_state, fork['branches']):
        art = save_artifact(state, {'run': bs['run']})
        artifacts[b['key']] = art['id']
        ev = evaluate(state, {'artifact': art['id'], 'material': material})
        evaluations[b['key']] = ev['id']
    base_ev = evaluate(state, {'artifact': fork['base_artifact'], 'material': material})

    ev_records = {'base': base_ev,
                  **{b['key']: state['evaluations'][evaluations[b['key']]] for b in fork['branches']}}
    keys = [b['key'] for b in fork['branches']]
    ka, kb = keys[0], keys[1]

    gain = {}
    gates = {}
    decisions = {}
    for k in keys:
        gain[k] = paired.analyze_pair(ev_records['base'], ev_records[k],
                                      label_left='base', label_right=k,
                                      bootstrap_draws=draws, seed=seed)
        gates[k] = paired.gate_check(base_ev['mse'], ev_records[k]['mse'], min_drop)
        decisions[k] = paired.decide_branch(gain[k], gates[k])
    ab = paired.analyze_pair(ev_records[ka], ev_records[kb],
                             label_left=ka, label_right=kb,
                             bootstrap_draws=draws, seed=seed)
    branch_winner = paired.compare_branches(ab)

    report_core = {'fork': fork['id'], 'at': at, 'material': material,
                   'base_artifact': fork['base_artifact'],
                   'artifacts': {'base': fork['base_artifact'], **artifacts},
                   'evaluations': {'base': base_ev['id'], **evaluations}}
    rid = fingerprint(report_core)
    report = {
        'id': rid,
        **report_core,
        'paired': True,
        'confidence': 0.95,
        'traversal': {'train_rows_per_round': train_n, 'added_rounds': at,
                      'traversed_added_samples': at * train_n,
                      'base_round': fork['base_round'],
                      'traversed_total_samples': (fork['base_round'] + at) * train_n,
                      'matching_rule': '双方自同一制品出发各完成相同新增轮数；每轮按行顺序覆盖全部训练行恰好一次'},
        'material_manifest': manifest,
        'branches': branch_state,
        'mse': {'base': base_ev['mse'],
                **{k: ev_records[k]['mse'] for k in keys}},
        'gain_vs_base': {k: {'analysis': gain[k].get('analysis'),
                             'readiness': gain[k]['readiness'],
                             'gate': gates[k], 'decision': decisions[k]} for k in keys},
        'branch_pair': {'keys': [ka, kb], 'analysis': ab.get('analysis'),
                        'readiness': ab['readiness'], 'winner': branch_winner},
        'policy': {'business_min_drop': min_drop, 'max_checkpoint_looks': 3,
                   'independent_unit': 'device', 'rows_per_device': 8},
        'event_seq': len(state['events']) + 1,
    }
    state['fork_reports'][rid] = report
    if rid not in fork['reports']:
        fork['reports'].append(rid)
    append(state, 'fork_checked', fork['id'], report=rid, at=at, material=material,
           mse={k: report['mse'][k] for k in ('base', *keys)})
    return report


def report(state, body):
    rid = body['report']
    require(rid in state.get('fork_reports', {}), '分叉报告不存在')
    return state['fork_reports'][rid]
