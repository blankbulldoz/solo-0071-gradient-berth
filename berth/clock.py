from .events import append
from .validation import integer
from .errors import require


def advance(state, body):
    require(not any(r['status']=='paused' for r in state['runs'].values()),'存在暂停运行，逻辑时钟保持不动')
    state['clock'] += integer(body['steps'],1,1000,'时钟步长')
    expired=[]
    for run in state['runs'].values():
        for shard in run['shards']:
            if shard['status']=='leased' and shard['lease']['deadline']<=state['clock']:
                event=append(state,'expired',run['id'],shard=shard['id'],**shard['lease'])
                expired.append(event)
                shard['status']='waiting'
                shard['lease']=None
    return {'clock':state['clock'],'expired':expired}
