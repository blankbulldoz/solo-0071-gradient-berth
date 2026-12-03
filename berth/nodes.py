from .errors import require
from .validation import name, integer


def register(state, body):
    key = name(body['name'])
    require(key not in state['nodes'], '节点名称已存在')
    node = {'id':key,'capacity':integer(body['capacity'],1,1000,'容量')}
    state['nodes'][key] = node
    return node


def is_busy(state, node_id):
    return any(shard['status']=='leased' and shard['lease']['node']==node_id for run in state['runs'].values() for shard in run['shards'])
