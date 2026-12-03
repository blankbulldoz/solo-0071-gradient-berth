from .leases import current
from .gradient import compute
from .shards import samples
from .events import append


def submit(state, body):
    run,shard=current(state,body)
    rows=samples(state['datasets'][run['plan']['dataset']],shard)
    shard['result']=compute(run['model'],rows)
    shard['status']='done'
    append(state,'submitted',run['id'],shard=shard['id'],attempt=shard['attempt'],n=shard['result']['n'],loss=shard['result']['loss'])
    return shard
