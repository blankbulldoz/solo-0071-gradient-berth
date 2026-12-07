from .events import append
from .validation import integer
from .errors import require
from . import drains


def advance(state, body):
    # 一般运行暂停的既有行为不变：只要存在暂停运行，整个逻辑时钟保持不动。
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
    # 节点排空的最晚时钟：只释放仍开放场次中到点的在途领取；
    # 已取消（resumed）场次的截止时钟不会生效。内部会顺带收敛可维护状态。
    drain_released = drains.release_due_deadlines(state)
    return {'clock':state['clock'],'expired':expired,'drain_released':drain_released}
