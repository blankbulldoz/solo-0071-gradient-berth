import copy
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
    partial = checkpoint.get('partial') if checkpoint is not None else None
    if checkpoint is None:
        model = initial(len(data['features']))
        offset = 0
        round_no = 1
    else:
        # 制品中的模型即待续轮的轮初权重（轮中制品保存的是本轮更新前权重）。
        model = copy.deepcopy(checkpoint['model'])
        offset = checkpoint['round']
        round_no = partial['round'] if partial and partial.get('round') else offset + 1
    run = {'id':key,'plan':plan,'round':round_no,'completed':offset,'model':model,'status':'running','history':[],'shards':split(data,plan['shard_size'],round_no),'parent':checkpoint['id'] if checkpoint else None}
    if partial:
        apply_partial_checkpoint(run, partial, checkpoint['id'])
    state['runs'][key] = run
    append(state,'created',key,parent=run['parent'])
    if partial:
        append(state,'restored',key,artifact=checkpoint['id'],round=round_no,
               embedded=run['resume']['embedded_shards'],
               to_compute=run['resume']['to_compute_shards'],
               budget=partial.get('budget'),used_bytes=partial.get('used_bytes'))
    return run


def apply_partial_checkpoint(run, partial, artifact_id):
    """把轮中制品的保存分类落到新运行的分片上。

    saved 片：行集合与制品计划一致，直接置 done 并原样挂接已获得的有效梯度；
    其余片：恢复为全新待发分片（attempt 清零、不携带旧领取/节点独占），
    由新运行重新领取计算。旧运行的领取状态完全不被读取或继承。
    """
    by_id = {shard['id']: shard for shard in run['shards']}
    embedded, to_compute = [], []
    for entry in partial.get('shards', []):
        shard = by_id.get(entry['id'])
        require(shard is not None, '续算制品中的分片与当前轮计划不一致')
        require(shard['rows'] == entry.get('rows'), '续算制品分片行集合与固定数据契约不一致')
        if entry.get('preservation') == 'saved' and entry.get('result') is not None:
            shard['status'] = 'done'
            shard['result'] = copy.deepcopy(entry['result'])
            shard['attempt'] = entry.get('attempt_at_save', shard['attempt'])
            shard['lease'] = None
            shard['preserved'] = True
            shard['preserved_artifact'] = artifact_id
            embedded.append(entry['id'])
        else:
            shard['status'] = 'waiting'
            shard['attempt'] = 0
            shard['lease'] = None
            shard['result'] = None
            to_compute.append(entry['id'])
    run['resume'] = {
        'artifact': artifact_id,
        'mode': 'partial_round',
        'round': partial.get('round', run['round']),
        'embedded_shards': embedded,
        'to_compute_shards': to_compute,
        'saved_shards': partial.get('saved_shards', embedded),
        'recompute_shards': partial.get('recompute_shards', []),
        'pending_shards': partial.get('pending_shards', []),
        'budget': partial.get('budget'),
        'used_bytes': partial.get('used_bytes'),
    }
    # 根级别名：恢复后哪些片已有可复用梯度、哪些仍需计算。
    run['preserved_shards'] = embedded
    run['to_compute_shards'] = to_compute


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
