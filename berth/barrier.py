from .runs import get, active
from .reduction import aggregate
from .update import descend
from .shards import split
from .events import append


def commit(state, body):
    run = get(state, body['run'])
    active(run)
    # 新存储把每轮历史单独存放；归约返回的运行需带齐历史以保持响应原结构。
    attach_history = getattr(state, 'attach_history', None)
    if attach_history is not None:
        attach_history(run)
    gradient = aggregate(run['shards'])
    model = descend(run['model'], gradient, run['plan']['rate'])
    entry = {'round': run['round'], 'gradient': gradient,
            'shards': run['shards'], 'model': model}
    run['history'].append(entry)
    record_round = getattr(state, 'record_round', None)
    if record_round is not None:
        record_round(run['id'], run['round'], entry)
    run['model'] = model
    run['completed'] = run['round']
    append(state, 'committed', run['id'], round=run['round'],
           n=gradient['n'], loss=gradient['loss'])
    if run['completed'] >= run['plan']['rounds']:
        run['status'] = 'complete'
        run['shards'] = []
    else:
        run['round'] += 1
        run['shards'] = split(state['datasets'][run['plan']['dataset']],
                              run['plan']['shard_size'], run['round'])
    return run
