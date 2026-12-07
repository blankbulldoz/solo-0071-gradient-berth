from . import datasets,nodes,runs,leases,clock,submission,barrier,artifacts,recovery,evaluation,inference,summary,clipping

ACTIONS={
    'dataset':datasets.register,'node':nodes.register,'run':runs.create,'claim':leases.claim,'advance':clock.advance,
    'submit':submission.submit,'commit':barrier.commit,'pause':lambda s,b:runs.set_paused(s,b,True),
    'resume':lambda s,b:runs.set_paused(s,b,False),'artifact':artifacts.save,'restore':recovery.restore,
    'evaluate':evaluation.evaluate,'infer':inference.infer,
    'clip_recompute':clipping.recompute,'recompute_clip':clipping.recompute,
    'clip_inspect':clipping.recompute,'clip_evidence':clipping.recompute,
    'sample_clip':clipping.recompute,'clip_sample':clipping.recompute,
}

READ_ONLY_ACTIONS={'infer','clip_recompute','recompute_clip','clip_inspect','clip_evidence','sample_clip','clip_sample'}


def execute_action(store, action, body):
    return store.perform(lambda state:ACTIONS[action](state,body),write=action not in READ_ONLY_ACTIONS)


def overview(store):
    return store.perform(summary.summarize,write=False)
