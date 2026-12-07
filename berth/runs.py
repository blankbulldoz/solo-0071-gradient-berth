from .errors import require
from .plans import create as make_plan
from .shards import split
from .model import initial
from .events import append


def create(state, body, checkpoint=None):
    plan = make_plan(state,body)
    data = state['datasets'][plan['dataset']]
    key = f'R{state["next_run"]:04d}'
    state['next_run'] += 1
    model = initial(len(data['features'])) if checkpoint is None else checkpoint['model']
    offset = 0 if checkpoint is None else checkpoint['round']
    run = {'id':key,'plan':plan,'round':offset+1,'completed':offset,'model':model,'status':'running','history':[],'shards':split(data,plan['shard_size'],offset+1),'parent':checkpoint['id'] if checkpoint else None}
    state['runs'][key] = run
    append(state,'created',key,parent=run['parent'])
    return run


def get(state, key):
    require(key in state['runs'], '运行不存在')
    return state['runs'][key]


def active(run):
    require(run['status']=='running','运行当前不可推进')


def set_paused(state, body, paused):
    run = get(state,body['run'])
    expected = 'running' if paused else 'paused'
    require(run['status']==expected,'当前运行状态不允许此操作')
    run['status'] = 'paused' if paused else 'running'
    append(state, run['status'], run['id'])
    attach_history = getattr(state, 'attach_history', None)
    if attach_history is not None:
        attach_history(run)
    return run
