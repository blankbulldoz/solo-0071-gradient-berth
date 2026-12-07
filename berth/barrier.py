from .runs import get, active
from .reduction import aggregate
from .update import descend
from .shards import split
from .events import append
from .clipping import round_clipping, policy_of_plan


def commit(state, body):
    run=get(state,body['run'])
    active(run)
    raw_gradient=aggregate(run['shards'])
    policy=policy_of_plan(run['plan'])
    clip=None if policy is None else round_clipping(run,state['datasets'][run['plan']['dataset']],raw_gradient)
    gradient=raw_gradient if clip is None else clip['gradient']
    model=descend(run['model'],gradient,run['plan']['rate'])
    entry={'round':run['round'],'gradient':gradient,'shards':run['shards'],'model':model}
    if clip is not None:
        evidence=clip['evidence']
        entry['clipping']=evidence
        state.setdefault('clip_evidence',{})[f"{run['id']}#{run['round']}"]=evidence
        append(state,'clipping',run['id'],round=run['round'],clipped=evidence['clipped_count'],total=evidence['total'],saved=evidence['evidence_saved'],budget=evidence['evidence_budget'])
    run['history'].append(entry)
    run['model']=model
    run['completed']=run['round']
    append(state,'committed',run['id'],round=run['round'],n=gradient['n'],loss=gradient['loss'])
    if run['completed']>=run['plan']['rounds']:
        run['status']='complete'
        run['shards']=[]
    else:
        run['round']+=1
        run['shards']=split(state['datasets'][run['plan']['dataset']],run['plan']['shard_size'],run['round'])
    return run
