from .errors import require
from .validation import name, integer


def register(state, body):
    key = name(body['name'])
    require(key not in state['nodes'], '节点名称已存在')
    node = {'id':key,'capacity':integer(body['capacity'],1,1000,'容量')}
    state['nodes'][key] = node
    return node


def is_busy(state, node_id):
    # 新存储用 shard 表上的部分唯一索引/关系查询回答这个跨运行不变量，
    # 无需装载所有运行的全部分片；普通字典状态保留旧的全量扫描。
    active_lease_exists = getattr(state, 'active_lease_exists', None)
    if active_lease_exists is not None:
        return active_lease_exists(node_id)
    return any(shard['status'] == 'leased' and shard['lease']['node'] == node_id
               for run in state['runs'].values() for shard in run['shards'])
