from .leases import current
from .gradient import compute
from .shards import samples
from .events import append
from . import drains


def submit(state, body):
    run,shard=current(state,body)
    rows=samples(state['datasets'][run['plan']['dataset']],shard)
    shard['result']=compute(run['model'],rows)
    shard['status']='done'
    append(state,'submitted',run['id'],shard=shard['id'],attempt=shard['attempt'],n=shard['result']['n'],loss=shard['result']['loss'])
    # 该领取消解后，若所属节点正处于排空且已无其他在途领取，场次收敛为可维护。
    drains.refresh(state)
    return shard
