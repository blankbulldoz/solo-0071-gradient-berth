from .identity import fingerprint
from .errors import require
from .validation import integer, number, flag


def create(state, body):
    key = body['dataset']
    require(key in state['datasets'], '训练集不存在')
    rate = number(body['rate'], '学习率')
    require(0 < rate <= 1, '学习率须大于零且不超过一')
    plan = {'dataset':key,'rounds':integer(body['rounds'],1,100,'轮次'),'rate':rate,'shard_size':integer(body['shard_size'],1,1000,'片大小')}
    if flag(body.get('redundant', False), '冗余开关'):
        plan['redundant'] = True
        plan['wait_threshold'] = integer(body.get('wait_threshold', 1), 1, 1000, '冗余等待阈值')
        plan['spare_budget'] = integer(body.get('spare_budget', 0), 0, 100000, '每轮冗余样本预算')
    return {'id':fingerprint(plan),**plan}
