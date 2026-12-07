"""节点排空（维护窗口）生命周期。

排空是**节点级**调度策略，与运行级暂停相互独立：

* 请求排空后，该节点不再获得任何新领取（``claim`` 拒绝）；
* 已在途的领取不受影响，仍按其自身租期截止与提交规则完成；
* 操作者可指定排空最晚逻辑时钟 ``deadline``：时钟到达后，该排空场次
  仍持有的在途领取被强制释放回待发，供其他节点接手；
* 在途领取全部消解（提交、自然到期或被截止释放）后，场次进入
  ``ready``——值守人员据此判断节点真正可以维护；
* ``resume`` 提前取消排空（维护取消），场次记为 ``resumed``，其最晚
  时钟随即作废；之后的新领取属于下一次排空场次，不会被旧截止误伤。

每场排空拥有独立编号与释放记录，事件流（``drain_*``）保留完整审计。
"""

from .errors import require
from .events import append
from .validation import integer

#: 仍处于排空模式、新领取一律拒绝的场次状态。
OPEN_STATUSES = ('draining', 'ready')
#: 场次状态：排空中（尚有或可能有阻塞）/ 已收敛可维护 / 已恢复调度（取消）。
STATUS_LABELS = {'draining': '排空中', 'ready': '可维护', 'resumed': '已恢复调度'}


def episode_id(state):
    key = f"D{state['next_drain']:04d}"
    state['next_drain'] += 1
    return key


def active_episode(state, node_id):
    """返回节点当前生效的排空场次（``draining``/``ready``），没有则 None。"""
    return next((ep for ep in state.get('drains', {}).values()
                 if ep['node'] == node_id and ep['status'] in OPEN_STATUSES), None)


def node_leases(state, node_id):
    """节点在所有运行中当前持有的活动领取，返回 ``(run, shard)`` 列表。"""
    held = []
    for run in state['runs'].values():
        for shard in run['shards']:
            if shard['status'] == 'leased' and shard['lease']['node'] == node_id:
                held.append((run, shard))
    return held


def _blocker(state, run, shard):
    lease = shard['lease']
    return {
        'run': run['id'],
        'shard': shard['id'],
        'attempt': lease['attempt'],
        'node': lease['node'],
        'deadline': lease['deadline'],
        'clock': state['clock'],
        'remaining': lease['deadline'] - state['clock'],
    }


def view(state, ep):
    """场次的对外视图：附带当前阻塞（仅开放场次）与可否维护标志。"""
    blockers = [_blocker(state, run, shard)
                for run, shard in node_leases(state, ep['node'])] if ep['status'] in OPEN_STATUSES else []
    return {
        **ep,
        'status_label': STATUS_LABELS.get(ep['status'], ep['status']),
        'blockers': blockers,
        'blocker_count': len(blockers),
        'maintenance_ready': ep['status'] == 'ready',
    }


def views(state):
    return [view(state, ep) for ep in state.get('drains', {}).values()]


def refresh(state):
    """把已无在途领取的排空场次收敛为 ``ready`` 并记录事件。

    仅做 ``draining -> ready`` 单向转移；``ready`` 仍保持节点停止接片，
    直到操作者显式 ``resume``。
    """
    for ep in state.get('drains', {}).values():
        if ep['status'] != 'draining':
            continue
        if node_leases(state, ep['node']):
            continue
        ep['status'] = 'ready'
        ep['ready_at'] = state['clock']
        append(state, 'drain_ready', None, drain=ep['id'], node=ep['node'], at=state['clock'])


def request_drain(state, body):
    """``POST /api/berth/drain``：请求节点排空，可带最晚截止时钟。"""
    node_id = body['node']
    require(node_id in state['nodes'], '节点不存在')
    require(active_episode(state, node_id) is None, '节点已在排空中，不能重复请求')

    deadline = body.get('deadline')
    if deadline is not None:
        deadline = integer(deadline, state['clock'] + 1, 1_000_000, '排空最晚时钟')

    note = body.get('note')
    if note is not None:
        require(isinstance(note, str) and len(note.strip()) <= 200, '维护备注长度无效')
        note = note.strip() or None

    ep = {
        'id': episode_id(state),
        'node': node_id,
        'requested_at': state['clock'],
        'deadline': deadline,
        'note': note,
        'status': 'draining',
        'ready_at': None,
        'resumed_at': None,
        'releases': [],
    }
    state.setdefault('drains', {})[ep['id']] = ep
    append(state, 'drain_requested', None, drain=ep['id'], node=node_id,
           deadline=deadline, note=note)
    # 请求时本就没有在途领取，则立即收敛为可维护。
    refresh(state)
    return view(state, ep)


def resume_drain(state, body):
    """``POST /api/berth/drain_resume``：取消排空并恢复节点接片。"""
    node_id = body['node']
    require(node_id in state['nodes'], '节点不存在')
    ep = active_episode(state, node_id)
    require(ep is not None, '节点当前没有进行中的排空场次')
    ep['status'] = 'resumed'
    ep['resumed_at'] = state['clock']
    append(state, 'drain_resumed', None, drain=ep['id'], node=node_id,
           requested_at=ep['requested_at'], deadline=ep['deadline'])
    return view(state, ep)


def release_due_deadlines(state):
    """时钟推进后处理到达最晚时钟的开放场次，强制释放其在途领取。

    只处理仍开放（``draining``/``ready``）且截止时钟已到的场次；已取消
    （``resumed``）场次的截止时钟永久作废。释放与普通租期到期走同一状态
    转移（``leased -> waiting``、清空 lease、尝试号保留至下次领取递增），
    但记录独立的 ``drain_released`` 审计与场次释放台账。
    """
    released_events = []
    for ep in state.get('drains', {}).values():
        if ep['status'] not in OPEN_STATUSES:
            continue
        deadline = ep['deadline']
        if deadline is None or deadline > state['clock']:
            continue
        for run, shard in node_leases(state, ep['node']):
            lease = shard['lease']
            record = {
                'run': run['id'],
                'shard': shard['id'],
                'attempt': lease['attempt'],
                'node': lease['node'],
                'lease_deadline': lease['deadline'],
                'drain_deadline': deadline,
                'released_at': state['clock'],
                'reason': 'drain_deadline',
            }
            ep['releases'].append(record)
            event = append(state, 'drain_released', run['id'], drain=ep['id'],
                           node=lease['node'], shard=shard['id'], attempt=lease['attempt'],
                           lease_deadline=lease['deadline'], drain_deadline=deadline,
                           reason='drain_deadline')
            released_events.append(event)
            shard['status'] = 'waiting'
            shard['lease'] = None
    refresh(state)
    return released_events
