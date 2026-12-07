from . import datasets,nodes,runs,leases,clock,submission,barrier,artifacts,recovery,evaluation,inference,summary,contract

ACTIONS={
    'dataset':datasets.register,'node':nodes.register,'run':runs.create,'claim':leases.claim,'advance':clock.advance,
    'submit':submission.submit,'commit':barrier.commit,'pause':lambda s,b:runs.set_paused(s,b,True),
    'resume':lambda s,b:runs.set_paused(s,b,False),'artifact':artifacts.save,'restore':recovery.restore,
    'evaluate':evaluation.evaluate,'infer':inference.infer,
    # 跨输入契约热启动（D4）：主入口 + 命名别名
    'contract_plan':contract.plan_action,'contract_analyze':contract.plan_action,
    'warmstart':contract.warmstart,'warm_start':contract.warmstart,
    'contract_warmstart':contract.warmstart,
}

# 只读动作不在事务中写入状态（契约分析为纯分析；infer 仅推理）。
READONLY_ACTIONS={'infer','contract_plan','contract_analyze'}


def execute_action(store, action, body):
    return store.perform(lambda state:ACTIONS[action](state,body),write=action not in READONLY_ACTIONS)


def overview(store):
    return store.perform(summary.summarize,write=False)
