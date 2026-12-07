from .leases import identify
from .gradient import compute
from .shards import samples
from .events import append


def submit(state, body):
    run, shard, lease = identify(state, body)
    rows = samples(state['datasets'][run['plan']['dataset']], shard)
    winner_node = lease['node']
    winner_attempt = lease['attempt']
    losers = [item for item in [shard['lease'], *shard.get('backups', [])]
              if item is not None and item is not lease]
    shard['result'] = compute(run['model'], rows)
    shard['status'] = 'done'
    shard['lease'] = None
    shard['backups'] = []
    append(state, 'submitted', run['id'], shard=shard['id'],
           attempt=winner_attempt, n=shard['result']['n'], loss=shard['result']['loss'])
    if losers:
        append(state, 'adjudicated', run['id'], shard=shard['id'],
               winner=winner_node, winner_attempt=winner_attempt,
               losers=sorted(item['node'] for item in losers), role=lease['role'])
    return shard
