import math
from .artifacts import find
from .datasets import partition
from .model import predict
from .identity import fingerprint
from .errors import require


def evaluate(state, body):
    artifact=find(state,body['artifact'])
    rows=partition(state['datasets'][artifact['dataset']],'holdout')
    model=artifact['model']
    results=[]
    for row in rows:
        value=predict(model['weights'],model['bias'],row['x'])
        square=(value-row['y'])**2
        require(math.isfinite(square),'留出误差溢出')
        results.append({'id':row['id'],'prediction':value,'target':row['y'],'square':square})
    payload={'artifact':artifact['id'],'rows':results,'mse':math.fsum(r['square'] for r in results)/len(results)}
    key=fingerprint(payload)
    state['evaluations'][key]={'id':key,**payload}
    return state['evaluations'][key]
