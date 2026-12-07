from .errors import require
from .plans import create as make_plan
from .shards import split
from .scheduling import materialize
from .model import initial
from .events import append
from .validation import integer, number


def make_rate(body):
    rate = number(body['rate'], '学习率')
    require(0 < rate <= 1, '学习率须大于零且不超过一')
    return rate


def integer_rounds(body):
    return integer(body['rounds'], 1, 100, '轮次')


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


def create_planned(state, body, checkpoint=None):
    """按轮次分片规划建立运行；规划运行与固定片长运行并存，互不影响。"""
    schedule_id = body['schedule']
    require(schedule_id in state['schedules'], '分片规划不存在')
    schedule = state['schedules'][schedule_id]
    plan = {'dataset': schedule['dataset'], 'rounds': integer_rounds(body),
            'rate': make_rate(body), 'schedule': schedule_id, 'shard_size': None}
    data = state['datasets'][plan['dataset']]
    key = f'R{state["next_run"]:04d}'
    state['next_run'] += 1
    model = initial(len(data['features'])) if checkpoint is None else checkpoint['model']
    offset = 0 if checkpoint is None else checkpoint['round']
    run = {'id': key, 'plan': plan, 'round': offset + 1, 'completed': offset,
           'model': model, 'status': 'running', 'history': [],
           'shards': materialize(schedule, offset + 1),
           'parent': checkpoint['id'] if checkpoint else None}
    state['runs'][key] = run
    append(state, 'created', key, parent=run['parent'], schedule=schedule_id)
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
    append(state,run['status'],run['id'])
    return run
