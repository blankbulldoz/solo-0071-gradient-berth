from .artifacts import find
from .model import predict
from .validation import vector
from .errors import require


def infer(state, body):
    artifact=find(state,body['artifact'])
    names=state['datasets'][artifact['dataset']]['features']
    rows=body['vectors']
    require(isinstance(rows,list) and 1<=len(rows)<=500,'预测行数须在 1 至 500 之间')
    model=artifact['model']
    return {'artifact':artifact['id'],'features':names,'predictions':[predict(model['weights'],model['bias'],vector(row,len(names))) for row in rows]}
