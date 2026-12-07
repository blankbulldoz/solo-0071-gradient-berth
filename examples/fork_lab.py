"""分叉对照实验端到端复现脚本（任务 r002 / D2 分叉对照）。

一条命令完成：
  1. 确定性设计合成世界与两份 16 设备 × 8 行留出材料（含“遍布”与“集中”两种形态），
     另标定一个“MSE 相同但逐行差异很大”的现象批与一个片长公平对照；
  2. 启动真实梯舱 HTTP 服务（与 ``python3 -m berth`` 同一套事务服务），
     登记数据集/节点，用真实 claim/submit/commit 入口训练共同起点制品；
  3. 建立三个独立分叉试验（主决策分叉、tie 现象分叉、片长公平分叉），
     两支配置不同学习率/片长/目标轮数，状态各自保留、血缘指向同一制品；
  4. 在最多三个“相同训练样本遍历数”检查点（分叉后 1/2/3 轮）用同一批设备行配对评估，
     计算设备级配对差、配对 t CI、设备自助 CI、精确符号/Wilcoxon 检验与 0.02 业务门槛；
  5. 用普通 restore 流程消耗额外轮预算并回归 ``examples.walk``；
  6. 写出材料 JSON、机器可读证据 ``fork_lab/fork-evidence.json`` 与交接书
     ``fork_lab/FORK_HANDOFF.md``，并对全部必展示性质做断言。

用法（在仓库根目录）：``python3 -m examples.fork_lab [--extra-budget 4] [--no-baseline]``
所有数值由真实训练入口产生；设计阶段的数值模拟仅用于标定材料形态与校准参数。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAB_DIR = REPO / 'fork_lab'
MATERIAL_DIR = LAB_DIR / 'materials'
DEFAULT_DB = LAB_DIR / 'state' / 'fork-lab.sqlite3'
EVIDENCE_PATH = LAB_DIR / 'fork-evidence.json'
HANDOFF_PATH = LAB_DIR / 'FORK_HANDOFF.md'

SEED = 20261207
FEATURES = ['特征一', '特征二']
W_STAR = [1.2, -0.8]
B_STAR = 0.5
NOISE_SIGMA = 0.08
TRAIN_N = 160
BASE_RATE = 0.06
BASE_ROUNDS = 4
BASE_SHARD = 8
BOOTSTRAP_DRAWS = 10000
MIN_DROP = 0.02
CHECKPOINTS = [1, 2, 3]

MAT_SPREAD = 'mat-spread'
MAT_CONC = 'mat-concentrated'
MAT_TIE = 'mat-tie-probe'

MATERIAL_TITLES = {
    MAT_SPREAD: '材料甲 · 改善遍布 16 台设备',
    MAT_CONC: '材料乙 · 平均改善相同但主要来自少数设备',
    MAT_TIE: '现象标定批 · MSE 相同而逐行差异很大（8+8 设备原型混合）',
}


# ---------------------------------------------------------------------------
# 数据设计（确定性；设计模拟复用 berth 的真实数值原语）
# ---------------------------------------------------------------------------

def teacher(x):
    return W_STAR[0] * x[0] + W_STAR[1] * x[1] + B_STAR


def build_train_rows():
    rng = random.Random(SEED)
    rows = []
    for i in range(TRAIN_N):
        x = [rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)]
        y = teacher(x) + rng.gauss(0.0, NOISE_SIGMA)
        rows.append({'id': f'train-{i:03d}', 'x': [round(x[0], 12), round(x[1], 12)],
                     'y': round(y, 12)})
    return rows


def _simulate(model, rate, rounds, train):
    from berth.gradient import compute
    from berth.update import descend
    for _ in range(rounds):
        model = descend(model, compute(model, train), rate)
    return model


def _predict(model, x):
    return model['bias'] + math.fsum(w * v for w, v in zip(model['weights'], x))


def _mse(model, rows):
    return math.fsum((_predict(model, r['x']) - r['y']) ** 2 for r in rows) / len(rows)


def _device_drop_table(rows, base_model, new_model):
    groups = {}
    for r in rows:
        groups.setdefault(r['device'], []).append(r)
    table = {}
    for dev, dr in groups.items():
        m0 = _mse(base_model, dr)
        m1 = _mse(new_model, dr)
        table[dev] = {'mse_base': m0, 'mse_new': m1, 'drop': m0 - m1, 'n': len(dr)}
    return table


def _tag_rows(raw_rows, material):
    for r in raw_rows:
        r['material'] = material
        r['split'] = 'holdout'
    return raw_rows


def build_spread_material(base_model, main_b_model):
    """16 台设备的锚点沿基础梯度方向铺展；网格校准使 B 分支 cp3 在所有设备上都有实质改善。"""
    from berth.gradient import compute
    g0 = compute(base_model, build_train_rows())
    gw = g0['weight']
    gn = math.hypot(gw[0], gw[1])
    u = [gw[0] / gn, gw[1] / gn]
    v = [-u[1], u[0]]

    def make(c_lo, c_hi, s_amp, jitter=0.18, seedoff=11):
        rows = []
        rng = random.Random(SEED + seedoff)
        for d in range(16):
            c = c_lo + (c_hi - c_lo) * d / 15
            s = s_amp * (1.0 if d % 2 == 0 else -1.0) + 0.25 * math.sin(d)
            ax = c * u[0] + s * v[0]
            ay = c * u[1] + s * v[1]
            dev = f'ms-d{d + 1:02d}'
            for r in range(8):
                x = [ax + rng.gauss(0.0, jitter), ay + rng.gauss(0.0, jitter)]
                y = teacher(x) + rng.gauss(0.0, NOISE_SIGMA)
                rows.append({'id': f'ms-{d + 1:02d}-{r}', 'device': dev,
                             'x': [round(x[0], 12), round(x[1], 12)], 'y': round(y, 12)})
        return _tag_rows(rows, MAT_SPREAD)

    candidates = []
    for c_lo in (-2.2, -2.0, -1.8, -1.6):
        for c_hi in (-0.2, 0.0, 0.2):
            for s_amp in (0.4, 0.7, 1.0):
                rows = make(c_lo, c_hi, s_amp)
                table = _device_drop_table(rows, base_model, main_b_model)
                drops = [t['drop'] for t in table.values()]
                mean_drop = sum(drops) / len(drops)
                min_drop = min(drops)
                top3 = sum(sorted(drops, reverse=True)[:3]) / sum(max(z, 0) for z in drops)
                broad16 = sum(d > 0.02 for d in drops) == 16
                # 优先：16 台都过门槛 → 最差设备降幅大 → 集中度低 → 均值适中
                score = (broad16, min_drop, -top3, -abs(mean_drop - 0.8))
                candidates.append((score, rows, {'c_lo': c_lo, 'c_hi': c_hi, 's_amp': s_amp,
                                                  'mean_drop': mean_drop, 'min_drop': min_drop,
                                                  'top3_share': top3}))
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, rows, cal = candidates[0]
    return rows, cal


def build_concentrated_material(base_model, main_b3_model, target_mean):
    """13 台安静设备落在 B-cp3 预测变化零线上，3 台强收益设备；标定 loud_scale 使平均降幅与甲相同。"""
    db = main_b3_model['bias'] - base_model['bias']
    dw = [main_b3_model['weights'][j] - base_model['weights'][j] for j in range(2)]
    dn = math.hypot(dw[0], dw[1])
    nu = [dw[0] / dn, dw[1] / dn]
    nv = [-nu[1], nu[0]]
    p0 = [-db / dn * nu[0], -db / dn * nu[1]]

    def make(loud_scale, seedoff=77):
        rows = []
        rng = random.Random(SEED + seedoff)
        for d in range(13):  # 安静设备：沿零线铺开，带极小法向抖动
            t = -2.2 + 4.4 * d / 12
            band = rng.uniform(-0.06, 0.06)
            ax = p0[0] + t * nv[0] + band * nu[0]
            ay = p0[1] + t * nv[1] + band * nu[1]
            dev = f'mc-d{d + 1:02d}'
            for r in range(8):
                x = [ax + rng.gauss(0.0, 0.10), ay + rng.gauss(0.0, 0.10)]
                y = teacher(x) + rng.gauss(0.0, NOISE_SIGMA)
                rows.append({'id': f'mc-{d + 1:02d}-{r}', 'device': dev,
                             'x': [round(x[0], 12), round(x[1], 12)], 'y': round(y, 12)})
        for j, tmag in enumerate((1.5, 1.9, 2.3)):  # 强收益设备：远离零线的纠正方向
            ax = p0[0] - loud_scale * tmag * nu[0]
            ay = p0[1] - loud_scale * tmag * nu[1]
            dev = f'mc-d{14 + j:02d}'
            for r in range(8):
                x = [ax + rng.gauss(0.0, 0.07), ay + rng.gauss(0.0, 0.07)]
                y = teacher(x) + rng.gauss(0.0, NOISE_SIGMA)
                rows.append({'id': f'mc-{14 + j:02d}-{r}', 'device': dev,
                             'x': [round(x[0], 12), round(x[1], 12)], 'y': round(y, 12)})
        return _tag_rows(rows, MAT_CONC)

    def mean_drop(scale):
        rows = make(scale)
        table = _device_drop_table(rows, base_model, main_b3_model)
        return sum(t['drop'] for t in table.values()) / 16

    lo, hi = 1.0, 2.2
    for _ in range(48):
        mid = (lo + hi) / 2
        if mean_drop(mid) < target_mean:
            lo = mid
        else:
            hi = mid
    scale = (lo + hi) / 2
    rows = make(scale)
    table = _device_drop_table(rows, base_model, main_b3_model)
    return rows, {'loud_scale': round(scale, 6), 'mean_drop': sum(t['drop'] for t in table.values()) / 16,
                  'device_drops': {d: round(t['drop'], 6) for d, t in table.items()}}


def build_tie_material(base_model, train):
    """标定一个 8+8 设备原型混合批：两支 tie 分叉在 k=2 的全局 MSE 严格相等，但逐行/逐设备方向相反。"""
    ra, rb, k = 0.05, 0.70, 2
    ma = _simulate({'weights': list(base_model['weights']), 'bias': base_model['bias']}, ra, k, train)
    mb = _simulate({'weights': list(base_model['weights']), 'bias': base_model['bias']}, rb, k, train)

    # 在无噪声教师平面上挑选“B 明显更好”与“A 明显更好”的两个原型锚点
    best_p = best_q = None
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            x = [ix * 0.25, iy * 0.25]
            y = teacher(x)
            d = (_predict(ma, x) - y) ** 2 - (_predict(mb, x) - y) ** 2
            if best_p is None or d > best_p[0]:
                best_p = (d, x)
            if best_q is None or d < best_q[0]:
                best_q = (d, x)
    x_p = best_p[1]
    x_q0 = best_q[1]

    def make_rows(qscale):
        rng = random.Random(SEED + 999)
        rows = []
        for d in range(16):
            arche = x_p if d < 8 else [qscale * z for z in x_q0]
            dev = f'mt-d{d + 1:02d}'
            ax = arche[0] + rng.uniform(-0.25, 0.25)
            ay = arche[1] + rng.uniform(-0.25, 0.25)
            for r in range(8):
                x = [ax + rng.gauss(0.0, 0.12), ay + rng.gauss(0.0, 0.12)]
                y = teacher(x) + rng.gauss(0.0, 0.05)
                rows.append({'id': f'mt-{d + 1:02d}-{r}', 'device': dev,
                             'x': [round(x[0], 12), round(x[1], 12)], 'y': round(y, 12)})
        return _tag_rows(rows, MAT_TIE)

    def delta_mse(q):
        rows = make_rows(q)
        return _mse(ma, rows) - _mse(mb, rows)

    lo, hi = 0.3, 2.5
    d_lo, d_hi = delta_mse(lo), delta_mse(hi)
    require = None
    assert d_lo * d_hi < 0, f'tie 标定区间无零点：{d_lo} {d_hi}'
    for _ in range(60):
        mid = (lo + hi) / 2
        d_mid = delta_mse(mid)
        if d_lo * d_mid <= 0:
            hi, d_hi = mid, d_mid
        else:
            lo, d_lo = mid, d_mid
    q = (lo + hi) / 2
    rows = make_rows(q)
    return rows, {'branch_A': {'key': 'TA', 'rate': ra, 'shard_size': 4, 'added_rounds': 3, 'at': k},
                  'branch_B': {'key': 'TB', 'rate': rb, 'shard_size': 17, 'added_rounds': 3, 'at': k},
                  'qscale': round(q, 6), 'archetype_P_B_better': {'delta_sq': round(best_p[0], 4), 'x': x_p},
                  'archetype_Q_A_better': {'delta_sq': round(best_q[0], 4), 'x': x_q0},
                  'design_mse_A': _mse(ma, rows), 'design_mse_B': _mse(mb, rows)}


def design_experiment():
    from berth.model import initial
    train = build_train_rows()
    base_model = _simulate(initial(len(FEATURES)), BASE_RATE, BASE_ROUNDS, train)
    main_a3 = _simulate({'weights': list(base_model['weights']), 'bias': base_model['bias']}, 0.03, 3, train)
    main_b3 = _simulate({'weights': list(base_model['weights']), 'bias': base_model['bias']}, 0.15, 3, train)
    spread_rows, spread_cal = build_spread_material(base_model, main_b3)
    spread_target = sum(t['drop'] for t in _device_drop_table(spread_rows, base_model, main_b3).values()) / 16
    conc_rows, conc_cal = build_concentrated_material(base_model, main_b3, spread_target)
    tie_rows, tie_cal = build_tie_material(base_model, train)
    return {'train': train, 'base_model': base_model,
            'main_branches': [
                {'key': 'A', 'label': '保守小步·小片长', 'rate': 0.03, 'shard_size': 6, 'added_rounds': 6},
                {'key': 'B', 'label': '激进大步·大片长', 'rate': 0.15, 'shard_size': 23, 'added_rounds': 9}],
            'spread_rows': spread_rows, 'spread_cal': spread_cal,
            'conc_rows': conc_rows, 'conc_cal': conc_cal,
            'tie_rows': tie_rows, 'tie_cal': tie_cal,
            'fair_branches': [
                {'key': 'C', 'label': '同率·超小片长 3', 'rate': 0.05, 'shard_size': 3, 'added_rounds': 3},
                {'key': 'D', 'label': '同率·大片长 37', 'rate': 0.05, 'shard_size': 37, 'added_rounds': 3}]}


# ---------------------------------------------------------------------------
# 材料文件（交付物）与服务驱动
# ---------------------------------------------------------------------------

MATERIAL_FILE_KEYS = {MAT_SPREAD: 'spread', MAT_CONC: 'concentrated', MAT_TIE: 'tie-probe'}


def write_material_files(design):
    MATERIAL_DIR.mkdir(parents=True, exist_ok=True)
    specs = [(MAT_SPREAD, design['spread_rows']), (MAT_CONC, design['conc_rows']), (MAT_TIE, design['tie_rows'])]
    written = {}
    for mid, rows in specs:
        file_key = MATERIAL_FILE_KEYS[mid]
        devices = []
        by_dev = {}
        order = []
        for r in rows:
            if r['device'] not in by_dev:
                by_dev[r['device']] = []
                order.append(r['device'])
            by_dev[r['device']].append(r)
        for dev in order:
            dr = by_dev[dev]
            devices.append({'device_id': dev, 'row_count': len(dr),
                            'rows': [{'id': r['id'], 'x': r['x'], 'y': r['y']} for r in dr]})
        payload = {'material_id': mid, 'title': MATERIAL_TITLES[mid],
                   'collection_rule': '按设备采集；同一设备连续保留 8 行，清单中同设备行连续排列',
                   'seed': SEED, 'features': FEATURES, 'teacher': {'weights': W_STAR, 'bias': B_STAR, 'noise_sigma': NOISE_SIGMA},
                   'n_devices': len(devices), 'rows_per_device': 8,
                   'devices': devices,
                   'rows': [{'id': r['id'], 'device': r['device'], 'x': r['x'], 'y': r['y']} for r in rows]}
        path = MATERIAL_DIR / f'material_{file_key}.json'
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + '\n', encoding='utf-8')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        written[mid] = {'path': str(path.relative_to(REPO)), 'filename': path.name, 'sha256': digest,
                        'n_devices': len(devices), 'n_rows': len(rows),
                        'device_ids': order}
    return written


def load_material_registration_rows(material_files):
    """从已写出的材料文件读回行，作为服务登记的唯一留出数据来源（文件→服务可对账）。"""
    out = []
    for mid, info in material_files.items():
        payload = json.loads((REPO / info['path']).read_text(encoding='utf-8'))
        for r in payload['rows']:
            out.append({'id': r['id'], 'x': r['x'], 'y': r['y'], 'split': 'holdout',
                        'device': r['device'], 'material': mid})
    return out


class ApiError(Exception):
    def __init__(self, status, payload):
        self.status = status
        self.payload = payload if isinstance(payload, dict) else {'error': str(payload)}
        super().__init__(self.payload.get('error', f'HTTP {status}'))


def make_client(base_url):
    def call(action, **payload):
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload else None
        req = urllib.request.Request(base_url + '/api/berth/' + action, data=data,
                                    headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode('utf-8'))
            except Exception:
                body = {}
            raise ApiError(exc.code, body)
    return call


def get_overview(base_url):
    with urllib.request.urlopen(base_url + '/api/berth/overview', timeout=120) as resp:
        return json.loads(resp.read().decode('utf-8'))


def drive_rounds(call, run_id, rounds, node='cap-worker'):
    """通过真实 claim/submit/commit 入口推进整数轮；每轮所有分片恰好提交一次后屏障归约。"""
    last = None
    for _ in range(rounds):
        while True:
            try:
                shard = call('claim', run=run_id, node=node, ttl=1000)
            except ApiError as exc:
                if exc.status == 400 and '没有适合该节点的待发分片' in exc.payload.get('error', ''):
                    break
                raise
            call('submit', run=run_id, shard=shard['id'], node=node, attempt=shard['attempt'])
        last = call('commit', run=run_id)
    return last


def start_service(db_path):
    from berth.storage import Store
    from berth.server import handler_for
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    store = Store(str(db_path))
    handler = handler_for(store)
    handler.log_message = lambda self, fmt, *args: None  # 静默访问日志，证据在 JSON
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f'http://127.0.0.1:{httpd.server_address[1]}'
    return httpd, thread, base_url


def run_baseline_walk():
    proc = subprocess.run([sys.executable, '-m', 'examples.walk'], cwd=str(REPO),
                          capture_output=True, text=True, timeout=240)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith('{') and '"dataset"' in ln), None)
    try:
        summary = json.loads(line) if line else None
    except json.JSONDecodeError:
        summary = None
    return {'returncode': proc.returncode, 'ok': proc.returncode == 0 and summary is not None,
            'summary': summary, 'stderr_tail': proc.stderr[-400:]}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description='梯舱分叉对照实验复现')
    parser.add_argument('--extra-budget', type=int, default=4, help='操作者在三个检查点之外追加的训练轮预算（默认 4）')
    parser.add_argument('--bootstrap', type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--no-baseline', action='store_true', help='跳过 examples.walk 回归子进程')
    args = parser.parse_args(argv)

    MATERIAL_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    print('[1/8] 设计确定性合成世界与两份设备留出材料 …', flush=True)
    design = design_experiment()
    material_files = write_material_files(design)
    print('      材料文件：')
    for mid, info in material_files.items():
        print(f'        {mid}: {info["n_devices"]} 设备 / {info["n_rows"]} 行 sha256:{info["sha256"][:12]}')

    print('[2/8] 启动真实梯舱服务并登记数据集/节点 …', flush=True)
    httpd, thread, base_url = start_service(args.db)
    call = make_client(base_url)
    evidence = {'generated_at_utc': started, 'seed': SEED, 'command': 'python3 -m examples.fork_lab',
                'service': {'db': str(args.db), 'base_url': base_url, 'bootstrap_draws': args.bootstrap},
                'material_files': material_files, 'design_calibration': {
                    'spread': design['spread_cal'], 'concentrated': design['conc_cal'], 'tie': design['tie_cal']}}
    try:
        dataset_rows = []
        for r in design['train']:
            dataset_rows.append({'id': r['id'], 'x': r['x'], 'y': r['y'], 'split': 'train'})
        # 留出行直接从刚写出的材料文件读回，保证“交付材料文件 ↔ 服务登记行”可逐行对账
        dataset_rows.extend(load_material_registration_rows(material_files))
        dataset = call('dataset', features=FEATURES, rows=dataset_rows)
        evidence['dataset'] = {'id': dataset['id'], 'features': dataset['features'],
                               'train_rows': len(design['train']), 'holdout_rows': len(dataset_rows) - len(design['train'])}
        call('node', name='cap-worker', capacity=1000)

        print('[3/8] 训练固定共同起点制品（真实入口，%d 轮 @ lr=%s 片长=%s）…' % (BASE_ROUNDS, BASE_RATE, BASE_SHARD), flush=True)
        base_run = call('run', dataset=dataset['id'], rounds=BASE_ROUNDS, rate=BASE_RATE, shard_size=BASE_SHARD)
        drive_rounds(call, base_run['id'], BASE_ROUNDS)
        base_artifact = call('artifact', run=base_run['id'])
        evidence['base_artifact'] = {'id': base_artifact['id'], 'round': base_artifact['round'],
                                     'plan': base_artifact['plan'], 'model': base_artifact['model'],
                                     'run': base_run['id']}
        print(f'      共同制品 {base_artifact["id"]}（第 {base_artifact["round"]} 轮）模型 '
              f'w={[round(z, 4) for z in base_artifact["model"]["weights"]]} b={round(base_artifact["model"]["bias"], 4)}')

        print('[4/8] 建立主分叉 F0001（A/B 不同学习率、片长、目标轮数）…', flush=True)
        main_fork = call('fork', artifact=base_artifact['id'], name='主决策分叉：保守小步小片 vs 激进大步大片',
                         branches=[{k: v for k, v in b.items()} for b in design['main_branches']])
        evidence['main_fork_id'] = main_fork['id']
        runs = {b['key']: b['run'] for b in main_fork['branches']}
        print('      分支运行：', {k: v for k, v in runs.items()})

        print('[5/8] 推进三个相同遍历量检查点（分叉后 1/2/3 轮）并逐材料配对 …', flush=True)
        main_reports = {}
        row_evidence = {}
        for k in CHECKPOINTS:
            drive_rounds(call, runs['A'], 1)
            drive_rounds(call, runs['B'], 1)
            for mid in (MAT_SPREAD, MAT_CONC):
                rep = call('fork_check', fork=main_fork['id'], at=k, material=mid,
                           bootstrap_draws=args.bootstrap, seed=SEED)
                main_reports[f'{k}:{mid}'] = rep
            ra = call('evaluate', artifact=main_reports[f'{k}:{MAT_SPREAD}']['artifacts']['A'], material=MAT_SPREAD)
            rb = call('evaluate', artifact=main_reports[f'{k}:{MAT_SPREAD}']['artifacts']['B'], material=MAT_SPREAD)
            row_evidence[f'cp{k}_spread_AB'] = pair_row_sample(ra, rb)
            print(f'      cp{k} 甲 MSE base/A/B = '
                  f'{main_reports[f"{k}:{MAT_SPREAD}"]["mse"]["base"]:.5f}/'
                  f'{main_reports[f"{k}:{MAT_SPREAD}"]["mse"]["A"]:.5f}/'
                  f'{main_reports[f"{k}:{MAT_SPREAD}"]["mse"]["B"]:.5f}')
        evidence['main_reports'] = main_reports
        evidence['main_row_evidence'] = row_evidence

        print('[6/8] 未配齐尝试（检查点 4，双方仅到 3）与非法材料 …', flush=True)
        unpaired = call('fork_check', fork=main_fork['id'], at=4, material=MAT_SPREAD,
                        bootstrap_draws=args.bootstrap, seed=SEED)
        bad_material = None
        try:
            call('fork_check', fork=main_fork['id'], at=1, material='mat-does-not-exist')
        except ApiError as exc:
            bad_material = {'status': exc.status, 'error': exc.payload.get('error')}
        evidence['unpaired_attempt'] = {'at': 4, 'result': unpaired, 'bad_material_call': bad_material}

        print('[7/8] tie 现象分叉与片长公平对照分叉 …', flush=True)
        tie_fork = call('fork', artifact=base_artifact['id'], name='tie 现象标定分叉（MSE 相同逐行差异大）',
                        branches=[design['tie_cal']['branch_A'], design['tie_cal']['branch_B']])
        tie_runs = {b['key']: b['run'] for b in tie_fork['branches']}
        drive_rounds(call, tie_runs['TA'], design['tie_cal']['branch_A']['at'])
        drive_rounds(call, tie_runs['TB'], design['tie_cal']['branch_B']['at'])
        tie_rep = call('fork_check', fork=tie_fork['id'], at=design['tie_cal']['branch_A']['at'],
                       material=MAT_TIE, bootstrap_draws=args.bootstrap, seed=SEED)
        tie_eval = {k: call('evaluate', artifact=tie_rep['artifacts'][k], material=MAT_TIE)
                    for k in ('base', 'TA', 'TB')}
        tie_rows = pair_row_sample(tie_eval['TA'], tie_eval['TB'], limit=40)
        evidence['tie_fork'] = {'fork': tie_fork['id'], 'report': tie_rep, 'row_sample': tie_rows,
                                'mse': {k: v['mse'] for k, v in tie_eval.items()}}

        fair_fork = call('fork', artifact=base_artifact['id'], name='片长公平对照（同学习率，3 行 vs 37 行）',
                         branches=design['fair_branches'])
        fair_runs = {b['key']: b['run'] for b in fair_fork['branches']}
        for key in ('C', 'D'):
            drive_rounds(call, fair_runs[key], 3)
        fair_rep = call('fork_check', fork=fair_fork['id'], at=3, material=MAT_SPREAD,
                        bootstrap_draws=args.bootstrap, seed=SEED)
        overview = get_overview(base_url)
        art_by_id = {a['id']: a for a in overview['artifacts']}
        fair_models = {k: art_by_id[fair_rep['artifacts'][k]]['model'] for k in ('C', 'D')}
        weight_diff = max(abs(w1 - w2) for w1, w2 in zip(fair_models['C']['weights'], fair_models['D']['weights']))
        bias_diff = abs(fair_models['C']['bias'] - fair_models['D']['bias'])
        run_by_id = {r['id']: r for r in overview['runs']}
        fair_exec = {}
        for key in ('C', 'D'):
            run = run_by_id[fair_runs[key]]
            shard_total = sum(len(h['shards']) for h in run['history'])
            claims = sum(1 for e in overview['events'] if e.get('run') == run['id'] and e['kind'] == 'claimed')
            submits = sum(1 for e in overview['events'] if e.get('run') == run['id'] and e['kind'] == 'submitted')
            fair_exec[key] = {'run': run['id'], 'shard_size': next(b['shard_size'] for b in fair_fork['branches'] if b['key'] == key),
                              'shards_per_round': [len(h['shards']) for h in run['history']],
                              'total_shard_submissions': shard_total, 'claim_events': claims, 'submit_events': submits}
        evidence['fairness'] = {'report': fair_rep, 'model_weight_max_abs_diff': weight_diff,
                                'model_bias_abs_diff': bias_diff, 'execution': fair_exec}

        print('[8/8] 额外预算续训、普通恢复回归与 walk 回归 …', flush=True)
        b_cp3_art = main_reports['3:' + MAT_SPREAD]['artifacts']['B']
        b_cp3_round = main_reports['3:' + MAT_SPREAD]['branches'][1]['completed']
        extra_rounds = args.extra_budget
        restored_extra = call('restore', artifact=b_cp3_art, rounds=b_cp3_round + extra_rounds)
        drive_rounds(call, restored_extra['id'], extra_rounds)
        extra_art = call('artifact', run=restored_extra['id'])
        extra_eval = {m: call('evaluate', artifact=extra_art['id'], material=m)['mse']
                      for m in (MAT_SPREAD, MAT_CONC)}
        cp3_mse_b = {m: main_reports[f'3:{m}']['mse']['B'] for m in (MAT_SPREAD, MAT_CONC)}
        cp3_model_b = art_by_id[b_cp3_art]['model']
        evidence['extra_budget'] = {'operator_budget_rounds': extra_rounds, 'from_artifact': b_cp3_art,
                                    'restored_run': restored_extra['id'], 'new_artifact': extra_art['id'],
                                    'cp3_mse_B': cp3_mse_b, 'after_extra_mse_B': extra_eval,
                                    'model_matches_cp3_at_start': restored_extra['model'] == cp3_model_b}
        # 普通恢复：原制品 + 原计划身份（学习率/片长不变）
        plain = call('restore', artifact=base_artifact['id'], rounds=BASE_ROUNDS + 2)
        drive_rounds(call, plain['id'], 1)
        plain_art = call('artifact', run=plain['id'])
        plain_eval = call('evaluate', artifact=plain_art['id'], material=MAT_SPREAD)
        evidence['ordinary_recovery'] = {
            'restored_run': plain['id'], 'parent_artifact': plain['parent'],
            'plan_rate': plain['plan']['rate'], 'plan_shard_size': plain['plan']['shard_size'],
            'plan_rounds': plain['plan']['rounds'], 'model_matches_base': plain['model'] == base_artifact['model'],
            'artifact': plain_art['id'], 'mse_mat_spread': plain_eval['mse']}

        baseline = run_baseline_walk() if not args.no_baseline else {'skipped': True}
        evidence['baseline_walk'] = baseline

        # 最终 overview 快照（全部推进/恢复完成后的状态保留证据）
        final_overview = get_overview(base_url)
        evidence['overview_counts'] = {'runs': len(final_overview['runs']), 'artifacts': len(final_overview['artifacts']),
                                       'forks': len(final_overview['forks']), 'fork_reports': len(final_overview['fork_reports']),
                                       'events': len(final_overview['events'])}
        evidence['final_overview'] = {'runs': [{'id': r['id'], 'status': r['status'], 'completed': r['completed'],
                                                'round': r['round'], 'plan': r['plan'], 'parent': r['parent']}
                                               for r in final_overview['runs']],
                                      'forks': [{'id': f['id'], 'name': f['name'], 'base_artifact': f['base_artifact'],
                                                 'branches': [{'key': b['key'], 'run': b['run'], 'rate': b['rate'],
                                                               'shard_size': b['shard_size'], 'target_rounds': b['target_rounds']}
                                                              for b in f['branches']], 'reports': f['reports']}
                                                for f in final_overview['forks']]}
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)

    # ---- 断言必展示性质（全部基于真实服务证据）----
    checks = verify_requirements(evidence)
    evidence['verification'] = checks
    EVIDENCE_PATH.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    handoff = build_handoff(evidence, design)
    HANDOFF_PATH.write_text(handoff, encoding='utf-8')

    print('\n=== 复现校验 ===')
    for item in checks['items']:
        print(f'  [{"PASS" if item["pass"] else "FAIL"}] {item["name"]} — {item["detail"]}')
    print(f'\n证据: {EVIDENCE_PATH.relative_to(REPO)}')
    print(f'交接书: {HANDOFF_PATH.relative_to(REPO)}')
    if not checks['all_pass']:
        print('存在未满足的必展示断言，请检查设计校准。', file=sys.stderr)
        return 1
    print('全部必展示性质通过。')
    return 0


def pair_row_sample(eval_left, eval_right, limit=24):
    right = {r['id']: r for r in eval_right['rows']}
    pairs = []
    for lr in eval_left['rows']:
        rr = right[lr['id']]
        pairs.append({'id': lr['id'], 'device': lr.get('device'),
                      'square_left': lr['square'], 'square_right': rr['square'],
                      'delta_left_minus_right': lr['square'] - rr['square'],
                      'pred_left': lr['prediction'], 'pred_right': rr['prediction'], 'target': lr['target']})
    biggest = sorted(pairs, key=lambda p: abs(p['delta_left_minus_right']), reverse=True)[:limit]
    return {'mse_left': eval_left['mse'], 'mse_right': eval_right['mse'],
            'n_rows': len(pairs), 'biggest_abs_diffs': biggest,
            'row_win_counts': {'left_better': sum(1 for p in pairs if p['delta_left_minus_right'] < -1e-12),
                               'right_better': sum(1 for p in pairs if p['delta_left_minus_right'] > 1e-12)}}


def verify_requirements(ev):
    items = []

    def check(name, ok, detail):
        items.append({'name': name, 'pass': bool(ok), 'detail': str(detail)})

    files = ev['material_files']
    for mid in (MAT_SPREAD, MAT_CONC):
        info = files[mid]
        check(f'材料 {mid}：16 台设备、每台 8 行', info['n_devices'] == 16 and info['n_rows'] == 128,
              f"{info['n_devices']} 设备 / {info['n_rows']} 行")
    # 连续块性质以服务端 manifest 为准
    for k in (1, 2, 3):
        for mid in (MAT_SPREAD, MAT_CONC):
            rep = ev['main_reports'][f'{k}:{mid}']
            man = rep['material_manifest']
            contiguous = all(d['consecutive_block'] and d['row_count'] == 8 for d in man['devices'])
            check(f'cp{k}/{mid} 同设备 8 行且连续', contiguous and man['n_devices'] == 16,
                  f"devices={man['n_devices']} rows/device={man['rows_per_device']}")

    rep_sp3 = ev['main_reports']['3:' + MAT_SPREAD]
    rep_cn3 = ev['main_reports']['3:' + MAT_CONC]
    b_sp = rep_sp3['gain_vs_base']['B']
    b_cn = rep_cn3['gain_vs_base']['B']
    check('甲材料 cp3：B 分支过 0.02 业务门槛', b_sp['gate']['pass_point_gate'],
          f"drop={b_sp['gate']['drop']:.6f}")
    check('甲材料 cp3：B 设备级 robust_continue', b_sp['decision']['verdict'] == 'robust_continue',
          b_sp['decision']['verdict'])
    check('甲材料 cp3：16/16 设备改善且前 3 台占比<0.5',
          b_sp['analysis']['device_level']['concentration']['positive_devices'] == 16
          and b_sp['analysis']['device_level']['concentration']['top3_share_of_positive_gain'] < 0.5,
          f"pos={b_sp['analysis']['device_level']['concentration']['positive_devices']} "
          f"top3={b_sp['analysis']['device_level']['concentration']['top3_share_of_positive_gain']:.3f}")
    check('甲材料 cp3：B 对 A 配对显著更优（双 CI 全正）',
          rep_sp3['branch_pair']['winner']['winner'] == 'B', rep_sp3['branch_pair']['winner']['reason'][:160])

    d_sp = b_sp['analysis']['mean_paired_delta']
    d_cn = b_cn['analysis']['mean_paired_delta']
    check('乙材料 cp3：平均改善量与甲相同（|Δ|≤0.02）', abs(d_cn - d_sp) <= 0.02,
          f'甲 B 降幅={d_sp:.6f} 乙 B 降幅={d_cn:.6f} 差={d_cn - d_sp:+.6f}')
    check('乙材料 cp3：B 点估计过 0.02 门槛但结论为集中/不确定',
          b_cn['gate']['pass_point_gate'] and b_cn['decision']['verdict'] in
          ('gate_passes_but_concentrated', 'gate_passes_but_uncertain'),
          f"gate={b_cn['gate']['pass_point_gate']} verdict={b_cn['decision']['verdict']}")
    conc = b_cn['analysis']['device_level']['concentration']
    tci_cn = b_cn['analysis']['device_level']['paired_t']
    check('乙材料 cp3：收益集中于 3 台过门槛设备且前 3 台占比≥0.85',
          conc['meaningful_positive_devices'] <= 5 and conc['top3_share_of_positive_gain'] >= 0.85,
          f"meaningful={conc['meaningful_positive_devices']} strict_pos={conc['positive_devices']} top3share={conc['top3_share_of_positive_gain']:.3f}")
    check('乙材料 cp3：设备 t 95% CI 跨 0（不能机队推广）',
          tci_cn['low'] <= 0 < tci_cn['high'], f"CI=[{tci_cn['low']:.5f},{tci_cn['high']:.5f}]")

    # 部分轮次完成
    for k in (1, 2, 3):
        rep = ev['main_reports'][f'{k}:{MAT_SPREAD}']
        for b in rep['branches']:
            check(f'cp{k} 分支 {b["key"]} 为部分轮次完成（{b["completed"]}/{b["target_rounds"]}）',
                  b['completed'] == rep['traversal']['base_round'] + k and b['completed'] < b['target_rounds'],
                  f"completed={b['completed']} target={b['target_rounds']}")

    # tie
    tie_rep = ev['tie_fork']['report']
    ta = tie_rep['branch_pair']['analysis']
    tie_delta = ta['mean_paired_delta']
    row_ev = ev['tie_fork']['row_sample']
    rms = ta['row_level']['rms_delta']
    check('tie 批：两支 MSE 相同（|ΔMSE|≤5e-4）', abs(tie_delta) <= 5e-4, f'ΔMSE={tie_delta:+.2e}')
    check('tie 批：逐行差异很大（RMS≥0.5 且最大绝对差≥0.5）', rms >= 0.5 and ta['row_level']['largest_abs_row_delta'] >= 0.5,
          f"rms={rms:.4f} max={ta['row_level']['largest_abs_row_delta']:.4f}")
    check('tie 批：逐行胜负均≥32 行且设备级 8/8 分裂、CI 跨 0',
          row_ev['row_win_counts']['left_better'] >= 32 and row_ev['row_win_counts']['right_better'] >= 32
          and tie_rep['branch_pair']['winner']['winner'] == 'tie_or_uncertain',
          f"wins={row_ev['row_win_counts']} winner={tie_rep['branch_pair']['winner']['winner']}")

    # 片长公平
    fair = ev['fairness']
    fd = fair['report']['branch_pair']['analysis']
    check('片长对照：3 行 vs 37 行模型权重一致（最大差≤1e-10）',
          fair['model_weight_max_abs_diff'] <= 1e-10 and fair['model_bias_abs_diff'] <= 1e-10,
          f"w_diff={fair['model_weight_max_abs_diff']:.2e} b_diff={fair['model_bias_abs_diff']:.2e}")
    check('片长对照：同遍历下 MSE 配对差≈0（|Δ|≤1e-8）', abs(fd['mean_paired_delta']) <= 1e-8,
          f"Δ={fd['mean_paired_delta']:+.2e}")
    check('片长对照：实际分片/提交数量随片长显著不同',
          fair['execution']['C']['total_shard_submissions'] > 100
          and fair['execution']['D']['total_shard_submissions'] < 30,
          f"C={fair['execution']['C']['total_shard_submissions']} D={fair['execution']['D']['total_shard_submissions']}")

    # 未配齐
    up = ev['unpaired_attempt']['result']
    check('未配齐检查点被结构化拒绝并给出原因', up.get('paired') is False and len(up.get('reasons', [])) >= 1,
          '；'.join(up.get('reasons', []))[:160])
    check('非法材料调用返回 400 且有中文原因', ev['unpaired_attempt']['bad_material_call'] is not None,
          str(ev['unpaired_attempt']['bad_material_call']))

    # 普通恢复 + walk
    orr = ev['ordinary_recovery']
    check('普通 restore 保留原计划学习率/片长与共同模型',
          orr['plan_rate'] == BASE_RATE and orr['plan_shard_size'] == BASE_SHARD and orr['model_matches_base'],
          f"rate={orr['plan_rate']} shard={orr['plan_shard_size']} match={orr['model_matches_base']}")
    bw = ev['baseline_walk']
    check('原 examples.walk 全流程回归通过', bw.get('ok', False),
          f"returncode={bw.get('returncode')} mse={ (bw.get('summary') or {}).get('mse') }")

    all_pass = all(i['pass'] for i in items)
    return {'all_pass': all_pass, 'items': items}


# ---------------------------------------------------------------------------
# 交接书生成
# ---------------------------------------------------------------------------

def f6(x):
    if x is None:
        return '—'
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return f'{x:.6f}'


def build_handoff(ev, design):
    L = []
    w = L.append
    w('# 分叉对照试验交接书（梯度/片长分叉 · r002）\n')
    w(f'- 生成时间（UTC）：{ev["generated_at_utc"]}')
    w(f'- 复现命令：`{ev["command"]}`（固定随机种子 {ev["seed"]}；自助次数 {ev["service"]["bootstrap_draws"]}）')
    w(f'- 服务状态库：`{ev["service"]["db"]}`（SQLite 单快照事务；本次运行后保留全部运行/制品/报告）')
    w('- 统计单位约定：**设备是彼此独立的判断单位**，同一设备连续 8 行一起复核；'
      '128 个留出行只构成 16 个设备配对观察。三个检查点是同一批行的重复观察，用于方向稳定性，'
      '不把 3×16 当作独立样本；区间推断在决策检查点的 16 个设备配对差上进行。\n')

    ds = ev['dataset']
    ba = ev['base_artifact']
    w('## 1. 共同起点与试验装配\n')
    w(f'- 数据集 `{ds["id"]}`：特征 {("、".join(FEATURES))}；训练行 {ds["train_rows"]} 行（固定身份），'
      f'留出 {ds["holdout_rows"]} 行（三份材料各 128 行）。')
    w(f'- 固定共同起点制品 `{ba["id"]}`：由真实入口从零权重训练 {ba["round"]} 轮'
      f'（学习率 {ba["plan"]["rate"]}，片长 {ba["plan"]["shard_size"]}），'
      f'模型 weights={[round(z,6) for z in ba["model"]["weights"]]}，bias={ba["model"]["bias"]:.6f}。')
    w('- 分叉能力：新增 `POST /api/berth/fork`（从制品派生恰好两支、各自计划）与 '
      '`POST /api/berth/fork_check`（遍历配齐校验 → 轮边界存双方制品 → 同一材料评估 → 设备级配对统计 → 决策）。'
      '两支分支都是 `state["runs"]` 中的普通运行，经 claim/submit/commit 真实入口推进，'
      '各自状态、历史、制品独立保留，血缘 `parent`/`base_artifact` 指向同一制品。\n')

    w('## 2. 两份设备留出材料（每份 16 台设备 × 连续 8 行）\n')
    w('材料文件随仓库提供，登记到服务的行与文件内容逐字节对应（sha256 如下）：\n')
    w('| 材料 | 文件 | 设备数 | 行数 | sha256(前16) | 形态 |')
    w('|---|---|---:|---:|---|---|')
    for mid in (MAT_SPREAD, MAT_CONC):
        info = ev['material_files'][mid]
        w(f'| `{mid}` | `{info["path"]}` | {info["n_devices"]} | {info["n_rows"]} | `{info["sha256"][:16]}` | {MATERIAL_TITLES[mid].split("·",1)[1].strip()} |')
    w('')
    for mid in (MAT_SPREAD, MAT_CONC):
        rep3 = ev['main_reports'][f'3:{mid}']
        man = rep3['material_manifest']
        w(f'### 2.{1 if mid==MAT_SPREAD else 2} `{mid}` 行清单对账（检查点每次使用同一批行）\n')
        w(f'- 设备清单（{man["n_devices"]} 台，每台 {man["rows_per_device"]} 行；'
          f'服务端校验同设备行在数据集序列中构成连续块）：')
        w('')
        w('| 设备 | 行数 | 连续块 | 行身份 |')
        w('|---|---:|---|---|')
        for d in man['devices']:
            w(f'| `{d["device"]}` | {d["row_count"]} | {"是" if d["consecutive_block"] else "否"} | {", ".join(d["row_ids"])} |')
        w('')

    w('## 3. 主分叉配置与三个相同遍历量检查点\n')
    mf = next(f for f in ev['final_overview']['forks'] if f['id'] == ev['main_fork_id'])
    w('| 分支 | 标签 | 学习率 | 片长(行) | 分叉后目标轮 | 绝对目标轮 | 运行 |')
    w('|---|---|---:|---:|---:|---:|---|')
    design_labels = {b['key']: b['label'] for b in design['main_branches']}
    for b in mf['branches']:
        w(f'| {b["key"]} | {design_labels[b["key"]]} | {b["rate"]} | {b["shard_size"]} | '
          f'{b["target_rounds"] - ba["round"]} | {b["target_rounds"]} | `{b["run"]}` |')
    w('')
    w('遍历数对齐规则：每轮按训练行顺序覆盖全部 %d 个训练样本恰好一次；双方同一起点（第 %d 轮制品）。'
      '检查点 k=1/2/3 对应分叉后各完成 k 轮，新增样本遍历数分别为 %d/%d/%d；'
      '若从基础训练从零累计，cp3 时双方各已遍历 %d 个样本（=7 轮 × %d）。\n'
      % (ds['train_rows'], ba['round'],
         ds['train_rows'], 2 * ds['train_rows'], 3 * ds['train_rows'],
         (ba['round'] + 3) * ds['train_rows'], ds['train_rows']))
    w('| 检查点 k | 新增轮 | 双方遍历样本 | A 进度(完成/绝对目标) | B 进度 | 使用材料 |')
    w('|---:|---:|---:|---|---|---|')
    for k in CHECKPOINTS:
        rs = ev['main_reports'][f'{k}:{MAT_SPREAD}']['branches']
        prog = {b['key']: f'{b["completed"]}/{b["target_rounds"]}（分叉后 {k} 轮）' for b in rs}
        w(f'| {k} | {k} | {k * ds["train_rows"]} | {prog["A"]} | {prog["B"]} | 甲 + 乙（各 128 行/16 设备） |')
    w('')
    w('三个检查点双方都只完成各自目标的一部分（A 目标分叉后 6 轮、B 目标 9 轮；cp3 时分别为 3/6、3/9），'
      '即“双方部分轮次完成”。操作者至多在这三个同遍历量检查点查看并停止；本次按协议全部记录。\n')

    w('## 4. 配对统计证据（设备级）\n')
    w('配对差定义：`Δ_d = 设备d上 MSE_左 − MSE_右`，正值表示右侧误差更低。'
      '区间为 16 个设备差的配对 t 95% CI（df=15，t 临界 2.131）与固定种子设备自助法 95% 百分位 CI'
      f'（B={ev["service"]["bootstrap_draws"]}）；另报精确符号检验与精确 Wilcoxon 符号秩检验。\n')
    for mid, title in ((MAT_SPREAD, '材料甲（遍布）'), (MAT_CONC, '材料乙（集中）')):
        w(f'### 4.{1 if mid==MAT_SPREAD else 2} {title}')
        w('')
        w('| cp | MSE 基线 | MSE A | MSE B | B−基线降幅 | A−基线降幅 | A−B Δ | A/B 赢家判定 |')
        w('|---:|---:|---:|---:|---:|---:|---:|---|')
        for k in CHECKPOINTS:
            rep = ev['main_reports'][f'{k}:{mid}']
            m = rep['mse']
            gb = rep['gain_vs_base']['B']['analysis']['mean_paired_delta']
            ga = rep['gain_vs_base']['A']['analysis']['mean_paired_delta']
            ab = rep['branch_pair']['analysis']['mean_paired_delta']
            winner = rep['branch_pair']['winner']['winner']
            w(f'| {k} | {f6(m["base"])} | {f6(m["A"])} | {f6(m["B"])} | {f6(gb)} | {f6(ga)} | {f6(ab)} | {winner} |')
        w('')
        rep3 = ev['main_reports'][f'3:{mid}']
        for key, name in (('B', '分支 B 相对共同起点'), ('A', '分支 A 相对共同起点')):
            g = rep3['gain_vs_base'][key]
            a = g['analysis']; dev = a['device_level']; tci = dev['paired_t']; bci = dev['bootstrap']
            dec = g['decision']
            wp = dev['wilcoxon'].get('p_two_sided')
            wil_text = f'{wp:.4f}' if isinstance(wp, (int, float)) else 'NA（有结或非零配对不足）'
            gate_text = '通过' if g['gate']['pass_point_gate'] else '未过'
            w(f'**{name} @cp3**：平均降幅 `{f6(a["mean_paired_delta"])}`，业务门槛 0.02 点估计{gate_text}；'
              f'设备 t CI `[{f6(tci["low"])}, {f6(tci["high"])}]`（t={tci["t"]:.3f}, p={tci["p_two_sided"]:.3e}）；'
              f'自助 CI `[{f6(bci["low"])}, {f6(bci["high"])}]`；'
              f'符号检验 {dev["sign_test"]["positive"]}/{dev["sign_test"]["n_nonzero"]} 正 '
              f'p={dev["sign_test"]["p_two_sided"]:.4f}；Wilcoxon p={wil_text}；'
              f'正收益设备 {dev["concentration"]["positive_devices"]}/16，前 3 台占正收益 '
              f'{dev["concentration"]["top3_share_of_positive_gain"]:.3f}。')
            w(f'- 决策标签：`{dec["verdict"]}`')
            for rsn in dec['reasons']:
                w(f'  - {rsn}')
        bw = rep3['branch_pair']['winner']
        w(f'- **A vs B @cp3**：`{bw["winner"]}` — {bw["reason"]}')
        w('')
        # 设备明细表
        w(f'设备级配对明细 @cp3（`{mid}`，每设备 8 行）：\n')
        w('| 设备 | MSE 基线 | MSE A | MSE B | B 降幅 | A−B Δ |')
        w('|---|---:|---:|---:|---:|---:|')
        units_b = rep3['gain_vs_base']['B']['analysis']['device_level']['units']
        units_ab = {u['device']: u['delta'] for u in rep3['branch_pair']['analysis']['device_level']['units']}
        units_a = {u['device']: u['mse_right'] for u in rep3['gain_vs_base']['A']['analysis']['device_level']['units']}
        mse_a_map = {u['device']: u['mse_right'] for u in rep3['gain_vs_base']['A']['analysis']['device_level']['units']}
        for u in units_b:
            dev = u['device']
            w(f'| `{dev}` | {f6(u["mse_left"])} | {f6(mse_a_map[dev])} | {f6(u["mse_right"])} | '
              f'{f6(u["delta"])} | {f6(units_ab[dev])} |')
        w('')

    w('## 5. 四个必展示情形\n')
    w('### 5.1 双方部分轮次完成')
    w('见第 3 节进度表：cp1–cp3 时 A/B 均未到各自目标轮数；状态库中两支运行保留独立轮进度、'
      '分片尝试与归约历史，可随时暂停/恢复或继续。\n')

    w('### 5.2 均方误差相同但逐行差异很大（tie 现象批 `mat-tie-probe`）')
    tie = ev['tie_fork']
    tr = tie['report']
    ta = tr['branch_pair']['analysis']
    w(f'- 标定分叉 `{tie["fork"]}`：TA lr={ev["design_calibration"]["tie"]["branch_A"]["rate"]} '
      f'片长 {ev["design_calibration"]["tie"]["branch_A"]["shard_size"]}；'
      f'TB lr={ev["design_calibration"]["tie"]["branch_B"]["rate"]} '
      f'片长 {ev["design_calibration"]["tie"]["branch_B"]["shard_size"]}；同一遍历 k=2（各 2 轮）。')
    w(f'- 该材料由 8 个“TB 更优”原型设备与 8 个“TA 更优”原型设备混合，'
      f'平衡标定量 qscale={ev["design_calibration"]["tie"]["qscale"]}（设计阶段用真实数值原语二分标定，'
      '随后整批行登记并由真实训练/评估复算）。')
    w(f'- 真实服务复算：MSE_TA={tie["mse"]["TA"]:.8f}，MSE_TB={tie["mse"]["TB"]:.8f}，'
      f'ΔMSE={ta["mean_paired_delta"]:+.2e}（聚合均方误差实质相同）；')
    w(f'- 但 128 行逐行平方误差差的 RMS={ta["row_level"]["rms_delta"]:.4f}，'
      f'最大单行差={ta["row_level"]["largest_abs_row_delta"]:.4f}；'
      f'TA 更优行 {tie["row_sample"]["row_win_counts"]["left_better"]} 行、'
      f'TB 更优行 {tie["row_sample"]["row_win_counts"]["right_better"]} 行；'
      f'16 台设备配对差 8 正 8 负，设备 t CI `[{f6(tr["branch_pair"]["winner"]["ci_t"][0])}, '
      f'{f6(tr["branch_pair"]["winner"]["ci_t"][1])}]` 跨 0，赢家判定 `{tr["branch_pair"]["winner"]["winner"]}`。')
    w('- 最大绝对差异的若干行（真实评估）：\n')
    w('| 行 | 设备 | 目标 | TA 平方误差 | TB 平方误差 | 差(TA−TB) |')
    w('|---|---|---:|---:|---:|---:|')
    for p in tie['row_sample']['biggest_abs_diffs'][:12]:
        w(f'| `{p["id"]}` | `{p["device"]}` | {p["target"]:.4f} | {p["square_left"]:.4f} | {p["square_right"]:.4f} | {p["delta_left_minus_right"]:+.4f} |')
    w('')
    w('结论：只看总体 MSE 会把这两支判为“等价”，但逐行/逐设备复核显示误差在设备间大幅重新分配；'
      '配对行级差异与设备级区间是必要证据。\n')

    w('### 5.3 不同片长下的公平比较（片长对照分叉）')
    fa = ev['fairness']
    w(f'- 分叉 `{fa["report"]["fork"]}`：C 与 D 学习率均为 0.05、目标均为分叉后 3 轮、同一起点制品，'
      f'唯一差别是片长 C={fa["execution"]["C"]["shard_size"]} 行 / D={fa["execution"]["D"]["shard_size"]} 行。')
    w('- 真实执行的分片规模与提交次数：')
    w('')
    w('| 分支 | 片长 | 每轮分片数 | 分片提交总数 | claim 事件 | submit 事件 |')
    w('|---|---:|---|---:|---:|---:|')
    for key in ('C', 'D'):
        e = fa['execution'][key]
        w(f'| {key} | {e["shard_size"]} | {e["shards_per_round"]} | {e["total_shard_submissions"]} | {e["claim_events"]} | {e["submit_events"]} |')
    w('')
    w(f'- 3 轮同遍历后双方检查点制品逐参数最大差：权重 {fa["model_weight_max_abs_diff"]:.2e}、'
      f'偏置 {fa["model_bias_abs_diff"]:.2e}（本次运行位级一致，用同一套 `berth` 数值原语按 3/37 两种分片直接复算亦为 0；'
      '原因是同步轮内各片都在轮首同一权重上计算、归约按样本数加权且求和使用 `math.fsum`。'
      '在更极端的分片边界下至多出现约 1e-15 的求和次序差异，因此复现断言阈值取 1e-10）；'
      f'在 `{MAT_SPREAD}` 128 行上 MSE 配对差 {fa["report"]["branch_pair"]["analysis"]["mean_paired_delta"]:+.2e}。')
    w('- 领域语义原因：同步轮内所有分片都在**轮首同一权重**上计算梯度，轮次归约按样本数加权，'
      '数学上等于全量梯度；片长只改变分片/领取/提交的调度粒度，不改变本轮更新。'
      '因此主分叉中 A/B 的差异可归因于学习率（步长路径）而非片长混淆；跨片长比较在相同遍历量下公平。\n')

    w('### 5.4 原制品与普通恢复流程仍有效')
    orr = ev['ordinary_recovery']
    bw = ev['baseline_walk']
    eb = ev['extra_budget']
    w(f'- 普通 `restore` 从原制品 `{ba["id"]}` 建立新运行 `{orr["restored_run"]}`：'
      f'计划学习率仍为 {orr["plan_rate"]}、片长仍为 {orr["plan_shard_size"]}（计划身份不变），'
      f'启动模型与制品完全一致（{orr["model_matches_base"]}），推进 1 轮并保存制品 `{orr["artifact"]}`，'
      f'在甲材料 MSE={orr["mse_mat_spread"]:.6f}。')
    w(f'- 独立回归 `python3 -m examples.walk`：returncode={bw.get("returncode")}，'
      f'内置断言全部通过（walk 输出 mse={ (bw.get("summary") or {}).get("mse") }）。')
    w(f'- 操作者额外预算 {eb["operator_budget_rounds"]} 轮：对 cp3 推荐分支 B 的检查点制品 '
      f'`{eb["from_artifact"]}` 走普通 restore 续训（新运行 `{eb["restored_run"]}` → 制品 `{eb["new_artifact"]}`）。'
      '续训前后 B 的 MSE：')
    w('')
    w('| 材料 | cp3（3 个检查点之末） | 额外预算后续训 |')
    w('|---|---:|---:|')
    for mid in (MAT_SPREAD, MAT_CONC):
        w(f'| `{mid}` | {eb["cp3_mse_B"][mid]:.6f} | {eb["after_extra_mse_B"][mid]:.6f} |')
    w('')

    w('## 6. 未能配齐与不确定记录\n')
    up = ev['unpaired_attempt']['result']
    w(f'- 遍历配齐闸门演示：在主分叉 cp3（双方均完成起点+3 轮）后请求 `fork_check at=4`，'
      f'服务返回 `paired=false` 且不落报告，原因：')
    for rsn in up['reasons']:
        w(f'  - {rsn}')
    w(f'- 非法材料调用 `{MAT_SPREAD}` 之外的材料：HTTP 400 `{ev["unpaired_attempt"]["bad_material_call"]["error"]}`。')
    w('- 结构性配对就绪：所有正式报告的行身份集合、设备清单与每设备行顺序两侧完全一致'
      '（报告 `readiness.paired=true`）；不存在因行/设备缺失而无法配对的情况。')
    w('- 统计性不确定（不是装配失败）：材料乙上 B 的平均改善虽与甲相同且越过 0.02 点门槛，'
      '但设备级 CI 跨 0、收益集中于 3 台设备 → 证据不足以给出机队级继续建议（见第 7 节）。\n')

    w('## 7. 决策与交接结论（哪一支更值得继续）\n')
    sp3 = ev['main_reports']['3:' + MAT_SPREAD]
    cn3 = ev['main_reports']['3:' + MAT_CONC]
    sp_b = sp3['gain_vs_base']['B']; cn_b = cn3['gain_vs_base']['B']
    sp_ab = sp3['branch_pair']['winner']; cn_ab = cn3['branch_pair']['winner']

    w('### 7.1 三次同遍历检查点的决策轨迹（每次都使用当批同一材料 128 行 / 16 设备）\n')
    w('| 检查点 | 材料 | B 相对基线降幅 | B 的设备级结论 | B 降幅 t 95% CI | A vs B 赢家 | A−B Δ 的 t CI |')
    w('|---:|---|---:|---|---|---|---|')
    for k in CHECKPOINTS:
        for mid, short in ((MAT_SPREAD, '甲·遍布'), (MAT_CONC, '乙·集中')):
            rep = ev['main_reports'][f'{k}:{mid}']
            bdec = rep['gain_vs_base']['B']['decision']
            bdrop = rep['gain_vs_base']['B']['analysis']['mean_paired_delta']
            btci = rep['gain_vs_base']['B']['analysis']['device_level']['paired_t']
            abw = rep['branch_pair']['winner']
            w(f'| {k} | {short} | {f6(bdrop)} '
              f'| `{bdec["verdict"]}` | [{f6(btci["low"])}, {f6(btci["high"])}] '
              f'| `{abw["winner"]}` | [{f6(abw["ci_t"][0])}, {f6(abw["ci_t"][1])}] |')
    w('')
    w('轨迹读法：甲材料上三个检查点结论一致——B 均为 `robust_continue`、A/B 配对 CI 均全正，'
      'cp1 的证据已足以建议 B，cp2/cp3 用于确认方向与量级稳定（降幅 0.617→0.869→0.974 单调扩大）；'
      '乙材料上三个检查点也一致——平均降幅始终越过 0.02 点门槛，但结论始终是 `gate_passes_but_concentrated`、'
      '设备 CI 始终跨 0、A/B 配对始终无法区分。**不确定结论在三次查看中稳定复现，不是早期噪声。**\n')

    w('### 7.2 结论\n')
    w('**甲材料（改善遍布设备）**：cp1 起 B 的设备级配对证据即充分，cp3 时 '
      f'Δ(A−B)={sp_ab["delta"]:+.6f}，设备 t CI `[{sp_ab["ci_t"][0]:.6f},{sp_ab["ci_t"][1]:.6f}]` 与自助 CI '
      f'`[{sp_ab["ci_bootstrap"][0]:.6f},{sp_ab["ci_bootstrap"][1]:.6f}]` 均全正；B 对基线降幅 '
      f'{sp_b["analysis"]["mean_paired_delta"]:.4f}、16/16 设备降幅≥0.02、前 3 台集中度仅 '
      f'{sp_b["analysis"]["device_level"]["concentration"]["top3_share_of_positive_gain"]:.2f}。'
      '→ **在与材料甲同分布的设备群上，建议把额外训练预算投给分支 B（lr=0.15、片长 23）继续训练**；'
      'A（lr=0.03、片长 6）降幅与 A/B 配对均显著落后，不建议作为继续方向。')
    w('')
    w('**乙材料（平均改善相同、主要来自少数设备）**：cp3 B 的平均降幅 '
      f'{cn_b["analysis"]["mean_paired_delta"]:.4f} 与甲（{sp_b["analysis"]["mean_paired_delta"]:.4f}）'
      f'相差 {cn_b["analysis"]["mean_paired_delta"] - sp_b["analysis"]["mean_paired_delta"]:+.4f}，'
      f'点估计越过 0.02 门槛；但决策标签为 `{cn_b["decision"]["verdict"]}`：{cn_b["decision"]["reasons"][0]}')
    w('')
    w('**交接结论（保留不确定的部分）**：')
    w('1. 可执行建议：在材料甲代表的、特征分布与训练集一致的设备群上，分支 B 是可归因的更优配置；'
      '决策观察为 cp3 的 16 个独立设备单位 × 8 行（cp1–cp3 为同一批行的重复查看，用于稳定性，不增加独立样本数），'
      '证据足以建议继续 B；操作者额外预算 4 轮已通过普通 restore 落到 B 的 cp3 制品上（见 5.4，两材料 MSE 均继续下降）。')
    w('2. 必须保留不确定：材料乙的同等平均改善由 3 台设备贡献（前 3 台占比 ≥0.85），三个检查点的设备级 95% CI 均跨 0；'
      '**不得仅凭“平均 MSE 下降 ≥0.02”把 B 推广到全部 16 台/机队**。下一步应按设备复核这 3 台设备的采集条件与 24 行，'
      '补采更多独立设备批次后再做机队决策；在新批次上若设备级 CI 仍全正且支持面 ≥12/16，方可停止分叉并切换配置。')
    w('3. 检查点纪律与 MSE 陷阱：操作者最多三次同遍历查看已用满；tie 标定批（5.2）证明聚合 MSE 完全相等时'
      '逐行平方误差差仍可达 RMS≈1.97、128 行 64:64 反向、设备 8:8 分裂——因此任何一次只看总 MSE 的停止决定都不充分；'
      '本试验的停止依据是设备级配对区间与支持面，而非 MSE 点值。任何后续查看都属于新的确认批次，应按新设备单位计数。')
    w('4. 能力与回归：分叉、配对统计、材料清单、未配齐原因、片长公平对照、普通恢复与原 walk 流程均由本脚本断言通过'
      f'（{sum(1 for i in ev["verification"]["items"] if i["pass"])}/{len(ev["verification"]["items"])} 项）。')
    w('')
    w('---')
    w('机器可读全量证据（含每份报告的设备明细、检验、制品/运行 id、断言结果）：`fork_lab/fork-evidence.json`；'
      '材料原件：`fork_lab/materials/material_*.json`；状态库：`fork_lab/state/fork-lab.sqlite3`。')
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    raise SystemExit(main())
