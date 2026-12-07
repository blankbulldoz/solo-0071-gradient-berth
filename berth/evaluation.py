import math
from .artifacts import find
from .datasets import holdout_rows
from .model import predict
from .identity import fingerprint
from .errors import require


def evaluate(state, body):
    artifact = find(state, body['artifact'])
    material = body.get('material')
    rows = holdout_rows(state['datasets'][artifact['dataset']], material)
    require(rows, '指定留出材料没有可评估的行')
    model = artifact['model']
    results = []
    for row in rows:
        value = predict(model['weights'], model['bias'], row['x'])
        square = (value - row['y']) ** 2
        require(math.isfinite(square), '留出误差溢出')
        results.append({'id': row['id'], 'device': row.get('device'), 'material': row.get('material'),
                        'prediction': value, 'target': row['y'], 'square': square})
    payload = {'artifact': artifact['id'], 'material': material if material is not None else None,
               'rows': results, 'mse': math.fsum(r['square'] for r in results) / len(results)}
    key = fingerprint(payload)
    state['evaluations'][key] = {'id': key, **payload}
    return state['evaluations'][key]
