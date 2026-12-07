from . import datasets,nodes,runs,leases,clock,submission,barrier,artifacts,recovery,evaluation,inference,summary

ACTIONS={
    'dataset':datasets.register,'node':nodes.register,'run':runs.create,'claim':leases.claim,'advance':clock.advance,
    'submit':submission.submit,'commit':barrier.commit,'pause':lambda s,b:runs.set_paused(s,b,True),
    'resume':lambda s,b:runs.set_paused(s,b,False),'artifact':artifacts.save,
    'checkpoint':artifacts.save_partial,'partial_artifact':artifacts.save_partial,
    'restore':recovery.restore,
    'evaluate':evaluation.evaluate,'infer':inference.infer,
}


def execute_action(store, action, body):
    return store.perform(lambda state:ACTIONS[action](state,body),write=action!='infer')


def overview(store):
    return store.perform(summary.summarize,write=False)
