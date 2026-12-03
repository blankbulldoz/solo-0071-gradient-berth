from .runs import get
from .errors import require
from .identity import fingerprint
from .events import append


def save(state, body):
    run=get(state,body['run'])
    require(all(s['status']=='waiting' and s['attempt']==0 for s in run['shards']),'制品须在轮次边界生成')
    payload={'dataset':run['plan']['dataset'],'round':run['completed'],'plan':run['plan'],'model':run['model']}
    key=fingerprint(payload)
    if key not in state['artifacts']:
        state['artifacts'][key]={'id':key,**payload}
        append(state,'saved',run['id'],artifact=key)
    return state['artifacts'][key]


def find(state, key):
    require(key in state['artifacts'],'模型制品不存在')
    return state['artifacts'][key]
