from .errors import require
from .identity import fingerprint
from .validation import name, number, vector


def register(state, body):
    features = body['features']
    require(isinstance(features, list) and 1 <= len(features) <= 20, '特征数须在 1 至 20 之间')
    features = [name(x) for x in features]
    require(len(set(features)) == len(features), '特征名称重复')
    entries = body['rows']
    require(isinstance(entries, list) and 2 <= len(entries) <= 20000, '样本数量须在 2 至 20000 之间')
    rows = []
    seen = set()
    for item in entries:
        key = name(item['id'])
        require(key not in seen, '样本身份重复')
        seen.add(key)
        require(item['split'] in ('train', 'holdout'), '样本分区无效')
        device = None
        material = None
        if item.get('device') is not None:
            device = name(item['device'])
        if item.get('material') is not None:
            material = name(item['material'])
        rows.append({'id': key, 'x': vector(item['x'], len(features)), 'y': number(item['y'], '目标'),
                      'split': item['split'], 'device': device, 'material': material})
    require({r['split'] for r in rows} == {'train', 'holdout'}, '训练与留出分区均须有样本')
    data = {'features': features, 'rows': rows}
    key = fingerprint(data)
    state['datasets'][key] = {'id': key, **data}
    return state['datasets'][key]


def partition(data, kind):
    return [r for r in data['rows'] if r['split'] == kind]


def holdout_rows(data, material=None):
    """留出行；material 给定时只取该留出材料（按设备采集的清单批次）。"""
    rows = partition(data, 'holdout')
    if material is not None:
        material = name(material)
        rows = [r for r in rows if r.get('material') == material]
    return rows


def material_names(data):
    """返回数据集中登记的全部留出材料名（保持首次出现顺序）。"""
    names = []
    for r in partition(data, 'holdout'):
        m = r.get('material')
        if m is not None and m not in names:
            names.append(m)
    return names


def device_groups(rows):
    """按设备身份聚合行，保持清单中设备首次出现顺序；同设备行保持连续顺序。"""
    groups = {}
    order = []
    for row in rows:
        dev = row.get('device')
        if dev not in groups:
            groups[dev] = []
            order.append(dev)
        groups[dev].append(row)
    return [(dev, groups[dev]) for dev in order]


def material_manifest(data, material):
    """生成某份留出材料的设备清单（设备 → 连续 8 行身份等），用于交接对账。"""
    rows = holdout_rows(data, material)
    groups = device_groups(rows)
    devices = []
    for dev, dev_rows in groups:
        devices.append({'device': dev, 'row_count': len(dev_rows),
                        'row_ids': [r['id'] for r in dev_rows],
                        'consecutive_block': _is_consecutive_block(data, dev_rows)})
    return {'material': material, 'n_rows': len(rows), 'n_devices': len(groups),
            'rows_per_device': sorted({len(r) for _, r in groups}), 'devices': devices,
            'row_ids': [r['id'] for r in rows]}


def _is_consecutive_block(data, dev_rows):
    """同一设备的行在数据集行序列中是否构成连续块（采集规则：同设备连续保留 8 行）。"""
    if not dev_rows:
        return False
    positions = {r['id']: i for i, r in enumerate(data['rows'])}
    pos = [positions[r['id']] for r in dev_rows]
    return pos == list(range(min(pos), max(pos) + 1))
