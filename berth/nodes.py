from .errors import require
from .validation import name, integer


def register(state, body):
    key = name(body['name'])
    require(key not in state['nodes'], '节点名称已存在')
    node = {'id':key,'capacity':integer(body['capacity'],1,1000,'容量')}
    state['nodes'][key] = node
    return node


def is_busy(state, node_id, run_id=None):
    """节点是否存在有效领取。

    传入 run_id 时只检查该运行（同一训练谱系）内的在途领取：单节点在同一
    运行内同一时刻最多一个活动领取的不变量不变。恢复产生的新运行是独立续算
    谱系，不继承旧运行对节点的独占；旧运行仍可与新运行并行，其迟到提交按
    原领取身份在旧运行内校验。不传 run_id 时为全局检查（保留原语义）。
    """
    runs = (state['runs'][run_id],) if run_id is not None else state['runs'].values()
    return any(shard['status']=='leased' and shard['lease']['node']==node_id
               for run in runs for shard in run['shards'])
