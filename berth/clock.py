from .events import append
from .validation import integer
from .errors import require


def advance(state, body):
    require(not any(r['status']=='paused' for r in state['runs'].values()),'存在暂停运行，逻辑时钟保持不动')
    state['clock'] += integer(body['steps'],1,1000,'时钟步长')
    expired=[]
    for run in state['runs'].values():
        for shard in run['shards']:
            if shard['status'] != 'leased':
                continue
            # 冗余副本先到期：仅摘除该副本，原领取继续有效，预算保持已消耗。
            live_backups=[]
            for lease in shard.get('backups', []):
                if lease['deadline'] <= state['clock']:
                    event=append(state,'expired',run['id'],shard=shard['id'],**lease)
                    expired.append(event)
                else:
                    live_backups.append(lease)
            shard['backups']=live_backups
            # 主领取到期：仍存活的冗余副本升格为主领取；否则分片回归待发，等待重新派发。
            if shard['lease'] is not None and shard['lease']['deadline'] <= state['clock']:
                primary=shard['lease']
                event=append(state,'expired',run['id'],shard=shard['id'],**primary)
                expired.append(event)
                if live_backups:
                    promoted=live_backups.pop(0)
                    promoted['role']='primary'
                    shard['lease']=promoted
                    shard['backups']=live_backups
                    append(state,'promoted',run['id'],shard=shard['id'],
                           node=promoted['node'],attempt=promoted['attempt'],deadline=promoted['deadline'])
                else:
                    shard['status']='waiting'
                    shard['lease']=None
                    shard['backups']=[]
    return {'clock':state['clock'],'expired':expired}
