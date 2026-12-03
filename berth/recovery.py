from .artifacts import find
from .runs import create
from .errors import require
from .validation import integer


def restore(state, body):
    artifact=find(state,body['artifact'])
    rounds=integer(body['rounds'],artifact['round']+1,100,'目标轮次')
    plan={**artifact['plan'],'rounds':rounds}
    return create(state,plan,checkpoint=artifact)
