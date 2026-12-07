from .artifacts import find
from .runs import create
from .errors import require
from .validation import integer


def restore(state, body):
    artifact_id = body.get('artifact') or body.get('artifact_id') or body.get('checkpoint')
    artifact = find(state, artifact_id)
    if body.get('rounds') is not None:
        # 既有契约：目标轮次必须严格晚于制品已完成轮数。轮中制品的 round 是
        # 已完成轮数（进行轮号在 partial.round），因此续算轮本身允许作为目标。
        rounds = integer(body['rounds'], artifact['round'] + 1, 100, '目标轮次')
    else:
        # 未显式给出目标轮次时沿用制品计划的总轮数。
        rounds = artifact['plan']['rounds']
        require(rounds >= artifact['round'] + 1, '目标轮次不允许超过制品轮之后的下一轮')
    plan = {**artifact['plan'], 'rounds': rounds}
    # create 识别 artifact['partial']：轮中制品会在同一轮重建分片并挂接保留梯度；
    # 普通轮边界制品保持原恢复路径（从 artifact['round']+1 轮、制品权重开始）。
    return create(state, plan, checkpoint=artifact)
