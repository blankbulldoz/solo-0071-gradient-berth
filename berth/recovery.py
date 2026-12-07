from .artifacts import find
from .runs import create, create_planned
from .errors import require
from .validation import integer


def restore(state, body):
    artifact=find(state,body['artifact'])
    rounds=integer(body['rounds'],artifact['round']+1,100,'目标轮次')
    source=artifact['plan']
    if source.get('schedule'):
        return create_planned(state,{'schedule':source['schedule'],'rounds':rounds,'rate':source['rate']},checkpoint=artifact)
    plan={**source,'rounds':rounds}
    return create(state,plan,checkpoint=artifact)
