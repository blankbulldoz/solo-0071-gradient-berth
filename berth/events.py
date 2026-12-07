def append(state, kind, run, **details):
    # 新持久化层的状态门面在同一事务内分配全局序号并写入 event 表；
    # 直接以普通字典调用领域函数（含旧 blob 基准）时走原有内存语义。
    record_event = getattr(state, 'record_event', None)
    if record_event is not None:
        return record_event(kind, run, details)
    event = {'seq': len(state['events']) + 1, 'clock': state['clock'],
             'kind': kind, 'run': run, **details}
    state['events'].append(event)
    return event
