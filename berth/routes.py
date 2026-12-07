from . import datasets,nodes,runs,leases,clock,submission,barrier,artifacts,recovery,evaluation,inference,summary,drains

ACTIONS={
    'dataset':datasets.register,'node':nodes.register,'run':runs.create,'claim':leases.claim,'advance':clock.advance,
    'submit':submission.submit,'lease_check':leases.lease_check,'commit':barrier.commit,
    'pause':lambda s,b:runs.set_paused(s,b,True),
    'resume':lambda s,b:runs.set_paused(s,b,False),
    'drain':drains.request_drain,'drain_resume':drains.resume_drain,
    'artifact':artifacts.save,'restore':recovery.restore,
    'evaluate':evaluation.evaluate,'infer':inference.infer,
}

#: 不产生状态变更的操作（仍走事务读取，不回写快照）。
READ_ONLY={'infer','lease_check'}


def execute_action(store, action, body):
    return store.perform(lambda state:ACTIONS[action](state,body),write=action not in READ_ONLY)


def overview(store):
    return store.perform(summary.summarize,write=False)
