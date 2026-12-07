"""轮次分片规划：按节点容量与耗时（固定开销 + 每行耗时）在轮次时限内规划分片。

规划只依赖训练行顺序与节点画像，产出的分片与现有领取/提交/归约过程兼容：
每个分片带可选的归属节点 ``node``，领取时优先由归属节点取走；同节点单次仍
最多一个在途领取，因此同一节点的多个分片在一个轮次内顺序完成、互不重叠。

可行性依据（精确，而非估计）：
节点 i 单个分片处理 m 行耗时 ``overhead_i + per_row_i * m``，且分片行数不超过
容量 capacity_i。节点在一轮内可顺序领取多个分片，每个分片各付一次固定开销；
完成 m 行所需分片数为 ``ceil(m / capacity_i)``，总耗时
``k*overhead_i + per_row_i*m``。由此可得节点在时钟长度 T 内最多可交付的行数
q_i(T)，各节点并行，T 内完成 N 行当且仅当 ``sum(q_i(T)) >= N``。
对该容量和二分即可得到最早完成时间 T*；时限不足时不等式本身就是无法满足时限
的证据，且仍返回 T* 下可交付的最早方案，绝不返回空计划。
"""
from math import ceil
from .datasets import partition
from .errors import require
from .identity import fingerprint
from .validation import integer
from .events import append


def shard_count(capacity, rows):
    return ceil(rows / capacity)


def node_time(profile, rows):
    """节点在一轮内顺序完成 rows 行（按容量拆片）所需的逻辑时间。"""
    if rows <= 0:
        return 0
    return shard_count(profile['capacity'], rows) * profile['overhead'] + profile['per_row'] * rows


def shard_duration(profile, rows):
    """单个分片的处理时间。"""
    return profile['overhead'] + profile['per_row'] * rows


def delivered_rows(profile, limit):
    """给定时钟长度 limit，节点一轮内最多可交付的行数（可顺序领取多片）。

    对分片数 k 枚举：k 片最多装 k*capacity 行，受时间约束再收敛，取所有 k 的
    最大值；limit 内可行的 k 上界由固定开销给出。
    """
    best = 0
    max_shards = limit // profile['overhead']
    for k in range(1, max_shards + 1):
        by_time = (limit - k * profile['overhead']) // profile['per_row']
        best = max(best, min(k * profile['capacity'], by_time))
    return best


def _validate_nodes(state, body):
    entries = body['nodes']
    require(isinstance(entries, list) and 1 <= len(entries) <= 20, '节点画像数量须在 1 至 20 之间')
    profiles = []
    seen = set()
    for item in entries:
        key = item['node']
        require(isinstance(key, str) and key in state['nodes'], '节点不存在或未登记')
        require(key not in seen, '规划节点重复')
        seen.add(key)
        node = state['nodes'][key]
        overhead = integer(item['overhead'], 1, 1_000_000, '固定开销')
        per_row = integer(item['per_row'], 1, 1_000_000, '每行耗时')
        profiles.append({'node': key, 'capacity': node['capacity'],
                         'overhead': overhead, 'per_row': per_row})
    return profiles


def earliest_finish(profiles, total):
    """二分求全部 total 行的最早完成时间，并返回该时间下各节点可交付行数。"""
    upper = max(node_time(p, total) for p in profiles)
    lo, hi = 0, upper
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(delivered_rows(p, mid) for p in profiles) >= total:
            hi = mid
        else:
            lo = mid + 1
    return lo, [delivered_rows(p, lo) for p in profiles]


def split_for_node(profile, rows, start_index, train_ids, offset):
    """把分配给节点的 rows 行按容量切成顺序分片，返回 (分片列表, 新偏移, 新序号)。"""
    pieces = []
    remaining = rows
    index = start_index
    while remaining > 0:
        size = min(profile['capacity'], remaining)
        piece_rows = train_ids[offset:offset + size]
        require(len(piece_rows) == size, '规划行数与训练集行数不符')
        pieces.append({'id': f'1.{index}', 'node': profile['node'], 'rows': piece_rows,
                       'duration': shard_duration(profile, size)})
        offset += size
        remaining -= size
        index += 1
    return pieces, offset, index


def build_layout(data, profiles, sizes):
    """按节点顺序把训练行切成连续不重叠的分片，每节点可有多片，标注归属节点。"""
    train_ids = [r['id'] for r in partition(data, 'train')]
    layout, offset, index = [], 0, 1
    for profile, size in zip(profiles, sizes):
        pieces, offset, index = split_for_node(profile, size, index, train_ids, offset)
        layout.extend(pieces)
    require(offset == len(train_ids), '规划未恰好覆盖全部训练行')
    return layout


def plan_round(state, body):
    """独立规划入口：产出可执行分片计划、预计完成时间与时限可行性证据。"""
    key = body['dataset']
    require(key in state['datasets'], '训练集不存在')
    data = state['datasets'][key]
    profiles = _validate_nodes(state, body)
    deadline = integer(body['deadline'], 1, 1_000_000, '轮次时限')
    train = partition(data, 'train')
    total = len(train)
    eta, caps = earliest_finish(profiles, total)

    # 在最早完成时间下逐节点分配：先吃满该节点在 eta 内可交付的行数，末节点取剩余。
    sizes, remaining = [], total
    for cap in caps:
        size = min(cap, remaining)
        sizes.append(size)
        remaining -= size
    require(remaining == 0, '规划无法覆盖全部训练行')
    layout = build_layout(data, profiles, sizes)
    node_plan = [{'node': p['node'], 'capacity': p['capacity'],
                  'overhead': p['overhead'], 'per_row': p['per_row'],
                  'rows': size, 'shards': shard_count(p['capacity'], size),
                  'duration': node_time(p, size)}
                 for p, size in zip(profiles, sizes)]
    feasible = eta <= deadline
    evidence = {
        'criterion': '各节点时限内可交付行数之和 = sum(max_rows(overhead,per_row,capacity,limit)) >= 训练行数；'
                     '节点完成 m 行需 ceil(m/容量) 个分片，耗时 分片数*固定开销 + 每行耗时*m',
        'deadline_capacity': sum(delivered_rows(p, deadline) for p in profiles),
        'deadline_rows': total,
        'per_node_at_deadline': [
            {'node': p['node'], 'capacity': p['capacity'], 'overhead': p['overhead'],
             'per_row': p['per_row'], 'deliverable': delivered_rows(p, deadline)}
            for p in profiles],
        'earliest_finish': eta,
        'deadline': deadline,
        'satisfied': feasible}
    plan = {
        'dataset': key, 'rows': total, 'deadline': deadline,
        'nodes': node_plan, 'shards': layout, 'eta': eta,
        'feasible': feasible, 'evidence': evidence}
    plan_id = fingerprint(plan)
    record = {'id': plan_id, **plan}
    state['schedules'][plan_id] = record
    append(state, 'scheduled', plan_id, dataset=key, rows=total,
           deadline=deadline, eta=eta, feasible=feasible)
    return record


def materialize(schedule, round_number):
    """把规划布局落成运行使用的分片结构（与 leases/submission/barrier 兼容）。"""
    return [{'id': f'{round_number}.{i + 1}', 'node': s['node'], 'rows': list(s['rows']),
             'status': 'waiting', 'attempt': 0, 'lease': None, 'result': None}
            for i, s in enumerate(schedule['shards'])]
