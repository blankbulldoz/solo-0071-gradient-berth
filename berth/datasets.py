from .errors import require
from .identity import fingerprint
from .validation import name, number, vector


def register(state, body):
    features = body['features']
    require(isinstance(features, list) and 1 <= len(features) <= 20, '特征数须在 1 至 20 之间')
    features = [name(x) for x in features]
    require(len(set(features)) == len(features), '特征名称重复')
    entries = body['rows']
    require(isinstance(entries, list) and 2 <= len(entries) <= 1000, '样本数量须在 2 至 1000 之间')
    rows = []
    seen = set()
    for item in entries:
        key = name(item['id'])
        require(key not in seen, '样本身份重复')
        seen.add(key)
        require(item['split'] in ('train', 'holdout'), '样本分区无效')
        rows.append({'id':key,'x':vector(item['x'],len(features)),'y':number(item['y'],'目标'),'split':item['split']})
    require({r['split'] for r in rows} == {'train','holdout'}, '训练与留出分区均须有样本')
    data = {'features':features,'rows':rows}
    key = fingerprint(data)
    state['datasets'][key] = {'id':key,**data}
    return state['datasets'][key]


def partition(data, kind):
    return [r for r in data['rows'] if r['split'] == kind]
