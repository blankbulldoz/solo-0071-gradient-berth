from .identity import fingerprint
from .errors import require
from .validation import integer, number


def create(state, body):
    key = body['dataset']
    require(key in state['datasets'], '训练集不存在')
    rate = number(body['rate'], '学习率')
    require(0 < rate <= 1, '学习率须大于零且不超过一')
    plan = {'dataset':key,'rounds':integer(body['rounds'],1,100,'轮次'),'rate':rate,'shard_size':integer(body['shard_size'],1,1000,'片大小')}
    return {'id':fingerprint(plan),**plan}
