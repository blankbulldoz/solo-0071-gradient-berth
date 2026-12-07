from .errors import require, DomainError
from .runs import get, active
from .nodes import is_busy
from .drains import active_episode
from .validation import integer
from .events import append


def claim(state, body):
    run = get(state,body['run'])
    active(run)
    node = body['node']
    require(node in state['nodes'],'节点不存在')
    draining = active_episode(state,node)
    if draining is not None:
        raise DomainError(f"节点 {node} 正在排空（{draining['id']}），已停止分配新片")
    require(not is_busy(state,node),'节点已有在途分片')
    expiry = state['clock'] + integer(body['ttl'],1,1000,'租期')
    candidates=[s for s in run['shards'] if s['status']=='waiting' and len(s['rows'])<=state['nodes'][node]['capacity']]
    require(candidates,'没有适合该节点的待发分片')
    shard=candidates[0]
    shard['attempt']+=1
    shard['status']='leased'
    shard['lease']={'node':node,'deadline':expiry,'attempt':shard['attempt']}
    append(state,'claimed',run['id'],shard=shard['id'],**shard['lease'])
    return shard


def current(state, body):
    run=get(state,body['run'])
    active(run)
    shard=next((s for s in run['shards'] if s['id']==body['shard']),None)
    require(shard is not None and shard['status']=='leased','分片未在有效领取中')
    lease=shard['lease']
    require(lease['node']==body['node'] and lease['attempt']==body['attempt'] and lease['deadline']>state['clock'],'领取身份或期限无效')
    return run,shard


def lease_check(state, body):
    """只读核验领取身份是否当前有效，供节点/值守人员探测而不提交。"""
    _run, shard = current(state, body)
    lease = shard['lease']
    return {
        'valid': True,
        'clock': state['clock'],
        'run': body['run'],
        'shard': shard['id'],
        'node': lease['node'],
        'attempt': lease['attempt'],
        'deadline': lease['deadline'],
        'remaining': lease['deadline'] - state['clock'],
    }
