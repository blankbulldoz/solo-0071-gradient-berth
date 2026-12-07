from .errors import require, DomainError
from .runs import get, active
from .nodes import is_busy
from .validation import integer
from .events import append


def redundant(run):
    return run['plan'].get('redundant', False)


def leases_of(shard):
    """该分片当前全部在途领取：主领取在前，冗余副本随后。"""
    if shard['status'] != 'leased':
        return []
    result = []
    if shard['lease'] is not None:
        result.append(shard['lease'])
    result.extend(shard.get('backups', []))
    return result


def identify(state, body):
    run = get(state, body['run'])
    active(run)
    shard = next((s for s in run['shards'] if s['id'] == body['shard']), None)
    require(shard is not None and shard['status'] == 'leased', '分片未在有效领取中')
    lease = next((item for item in leases_of(shard)
                  if item['node'] == body['node'] and item['attempt'] == body['attempt']), None)
    require(lease is not None and lease['deadline'] > state['clock'], '领取身份或期限无效')
    return run, shard, lease


def claim(state, body):
    run = get(state, body['run'])
    active(run)
    node = body['node']
    require(node in state['nodes'], '节点不存在')
    require(not is_busy(state, node), '节点已有在途分片')
    expiry = state['clock'] + integer(body['ttl'], 1, 1000, '租期')
    capacity = state['nodes'][node]['capacity']
    waiting = [s for s in run['shards']
               if s['status'] == 'waiting' and len(s['rows']) <= capacity]
    if waiting:
        shard = waiting[0]
        shard['attempt'] += 1
        shard['status'] = 'leased'
        shard['lease'] = {'node': node, 'deadline': expiry, 'attempt': shard['attempt'],
                          'claimed_at': state['clock'], 'role': 'primary'}
        append(state, 'claimed', run['id'], shard=shard['id'],
               node=node, deadline=expiry, attempt=shard['attempt'])
        return shard
    if redundant(run):
        candidate = _replica_candidate(state, run, node, capacity)
        if candidate is not None:
            shard, blocked = candidate
            if blocked:
                raise DomainError('冗余样本预算不足，等待原租期处理')
            shard['attempt'] += 1
            lease = {'node': node, 'deadline': expiry, 'attempt': shard['attempt'],
                     'claimed_at': state['clock'], 'role': 'backup'}
            shard.setdefault('backups', []).append(lease)
            run['spare_spent'] += len(shard['rows'])
            append(state, 'replicated', run['id'], shard=shard['id'],
                   node=node, deadline=expiry, attempt=shard['attempt'],
                   primary=shard['lease']['node'], waited=state['clock'] - shard['lease']['claimed_at'],
                   rows=len(shard['rows']), spare_left=run['spare_budget'] - run['spare_spent'])
            return shard
    require(False, '没有适合该节点的待发分片')


def _replica_candidate(state, run, node, capacity):
    """返回 (分片, 是否仅被预算阻挡)；无候选时返回 None。"""
    eligible = []
    for shard in run['shards']:
        if shard['status'] != 'leased' or shard['lease'] is None:
            continue
        if shard['lease']['node'] == node or shard.get('backups'):
            continue
        if len(shard['rows']) > capacity:
            continue
        if state['clock'] - shard['lease']['claimed_at'] < run['plan']['wait_threshold']:
            continue
        eligible.append(shard)
    if not eligible:
        return None
    # 优先消弭轮尾拖延：等待最久者优先，同等待时长则大片优先，再按分片号稳定排序。
    eligible.sort(key=lambda s: (s['lease']['claimed_at'], -len(s['rows']), s['id']))
    affordable = [s for s in eligible if run['spare_budget'] - run['spare_spent'] >= len(s['rows'])]
    if affordable:
        return affordable[0], False
    return eligible[0], True
