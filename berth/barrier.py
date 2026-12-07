from .runs import get, active
from .reduction import aggregate
from .update import descend
from .shards import split
from .events import append


def commit(state, body):
    run=get(state,body['run'])
    active(run)
    gradient=aggregate(run['shards'])
    model=descend(run['model'],gradient,run['plan']['rate'])
    run['history'].append({'round':run['round'],'gradient':gradient,'shards':run['shards'],'model':model})
    run['model']=model
    run['completed']=run['round']
    append(state,'committed',run['id'],round=run['round'],n=gradient['n'],loss=gradient['loss'])
    if run['completed']>=run['plan']['rounds']:
        run['status']='complete'
        run['shards']=[]
    else:
        run['round']+=1
        run['shards']=split(state['datasets'][run['plan']['dataset']],run['plan']['shard_size'],run['round'])
        if run['plan'].get('redundant'):
            run['spare_spent']=0
    return run
