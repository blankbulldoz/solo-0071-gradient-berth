from .events import append
from .validation import integer
from .errors import require


def advance(state, body):
    # 新存储：暂停检查与到期回收都走 shard/run 的关系查询，只触碰
    # 暂停运行标记与当前处于 leased 的分片，不读取任何历史轮次或事件。
    has_paused_run = getattr(state, 'has_paused_run', None)
    leased_entries = getattr(state, 'leased_entries', None)
    if has_paused_run is not None and leased_entries is not None:
        require(not has_paused_run(), '存在暂停运行，逻辑时钟保持不动')
        state['clock'] += integer(body['steps'], 1, 1000, '时钟步长')
        expired = []
        for run_id, shard in leased_entries():
            if shard['lease']['deadline'] <= state['clock']:
                event = append(state, 'expired', run_id,
                                shard=shard['id'], **shard['lease'])
                expired.append(event)
                shard['status'] = 'waiting'
                shard['lease'] = None
        return {'clock': state['clock'], 'expired': expired}

    # 旧整快照状态：遍历全部运行与分片（重构前行为，供对比基准使用）。
    require(not any(r['status'] == 'paused' for r in state['runs'].values()),
            '存在暂停运行，逻辑时钟保持不动')
    state['clock'] += integer(body['steps'], 1, 1000, '时钟步长')
    expired = []
    for run in state['runs'].values():
        for shard in run['shards']:
            if shard['status'] == 'leased' and shard['lease']['deadline'] <= state['clock']:
                event = append(state, 'expired', run['id'],
                                shard=shard['id'], **shard['lease'])
                expired.append(event)
                shard['status'] = 'waiting'
                shard['lease'] = None
    return {'clock': state['clock'], 'expired': expired}
