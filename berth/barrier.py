from .runs import get, active
from .reduction import aggregate
from .update import descend
from .shards import split
from .scheduling import materialize
from .events import append


def next_shards(state, run):
    plan = run['plan']
    data = state['datasets'][plan['dataset']]
    if plan.get('schedule'):
        return materialize(state['schedules'][plan['schedule']], run['round'])
    return split(data, plan['shard_size'], run['round'])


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
        run['shards']=next_shards(state,run)
    return run
