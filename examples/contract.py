"""跨输入契约热启动 · 四情形端到端验证（D4）。

运行：``python3 -m examples.contract``

在一次性临时状态中启动真实 HTTP 服务，完整走通既有训练/制品链路得到旧制品，
再通过新增的 ``contract_plan`` / ``warmstart`` 入口验证：

1. S1 特征重排（同名字段换序，按名映射 + 置换矩阵）——精确保持；
2. S2 单位变换且含常数偏移（摄氏度↔华氏度、kg↔lb）——精确保持，偏置可复算；
3. S3 多个旧列由同一个新列线性合成（一列对两旧列）——精确保持，新模型宽度收窄；
4. S4 一列关系缺失且训练/留出分布不同：
   - S4a 新列不含缺失通道信息：drop/fit 均超出操作者给定留出上限 → 服务拒绝
     建制品，操作者显式 reject 并留审计；旧制品继续推理；
   - S4b 新列恰好是缺失通道的仿射新单位：配对训练最小二乘补全在留出上限内
     被显式接受，新制品与后续恢复运行绑定新数据身份。

所有断言通过即退出码 0，并打印可复算的证据 JSON。
"""

import json
import math
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

from berth.server import server


# ---------------------------------------------------------------------------
# HTTP 小工具
# ---------------------------------------------------------------------------

class Client:
    def __init__(self, base):
        self.base = base

    def call(self, action, **payload):
        req = urllib.request.Request(
            self.base + action,
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req) as resp:
            return json.load(resp)

    def overview(self):
        with urllib.request.urlopen(self.base + 'overview') as resp:
            return json.load(resp)

    def expect_400(self, action, **payload):
        try:
            self.call(action, **payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                return json.load(exc).get('error', '')
            raise AssertionError(f'期待 400，实际 {exc.code}')
        raise AssertionError(f'操作 {action} 期待被领域约束拒绝')


class Report:
    def __init__(self):
        self.checks = []

    def check(self, scenario, name, ok, detail=''):
        self.checks.append({'scenario': scenario, 'name': name,
                            'ok': bool(ok), 'detail': str(detail)[:400]})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail and not ok else ''))
        return ok

    @property
    def failed(self):
        return [c for c in self.checks if not c['ok']]


def train_artifact(cli, node, dataset_id, rounds=40, rate=0.06):
    """用真实分片执行器把数据集训练到轮次边界并保存旧制品（单分片覆盖全量）。"""
    cli.call('node', name=node, capacity=1000)
    run = cli.call('run', dataset=dataset_id, rounds=rounds, rate=rate, shard_size=1000)
    for _ in range(rounds):
        claim = cli.call('claim', run=run['id'], node=node, ttl=1000)
        cli.call('submit', run=run['id'], node=node, shard=claim['id'], attempt=claim['attempt'])
        run = cli.call('commit', run=run['id'])
    artifact = cli.call('artifact', run=run['id'])
    return artifact, run


def successor_train(cli, artifact_id, node, rounds=2):
    """从热启动制品恢复后继运行并真实训练若干轮，返回最终运行。"""
    run = cli.call('restore', artifact=artifact_id, rounds=rounds)
    for _ in range(rounds):
        claim = cli.call('claim', run=run['id'], node=node, ttl=1000)
        cli.call('submit', run=run['id'], node=node, shard=claim['id'], attempt=claim['attempt'])
        run = cli.call('commit', run=run['id'])
    return run


def h01(i, salt=0):
    return ((i * 37 + salt * 13) % 101) / 101.0


# ---------------------------------------------------------------------------
# 场景数据
# ---------------------------------------------------------------------------

def scenario_s1_rows():
    """S1：旧特征 [f1,f2]；新数据集同名字段换序为 [f2,f1]，数值不变。"""
    old, new = [], []
    for i in range(14):
        f1 = round(0.5 * i - 3, 4)
        f2 = round(0.7 * ((i * 3) % 7) - 1.4, 4)
        y = round(1.5 * f1 - 2.0 * f2 + 0.7, 6)
        rid = f's1t{i}'
        old.append({'id': rid, 'split': 'train', 'x': [f1, f2], 'y': y})
        new.append({'id': rid, 'split': 'train', 'x': [f2, f1], 'y': y})
    hold = []
    for j in range(6):
        f1 = round(0.4 * j + 1.0, 4)
        f2 = round(0.6 * ((j * 2) % 5) - 1.0, 4)
        y = round(1.5 * f1 - 2.0 * f2 + 0.7, 6)
        rid = f's1h{j}'
        hold.append((f1, f2))
        old.append({'id': rid, 'split': 'holdout', 'x': [f1, f2], 'y': y})
        new.append({'id': rid, 'split': 'holdout', 'x': [f2, f1], 'y': y})
    return old, new, hold


def scenario_s2_rows():
    """S2：温度 C→F（含 32 常数偏移），负载 kg→lb（纯缩放）。

    旧侧数值保持 O(1~10) 量级以便参考训练器稳定收敛；单位换算关系本身
    （5/9 与 -160/9、1/2.20462）不受数据取值范围影响。
    """
    old, new, hold_old, hold_new = [], [], [], []
    for i in range(14):
        tc = round(-2.0 + 0.32 * i, 4)          # -2 .. 2.16 ℃
        kg = round(2.0 + 0.8 * ((i * 5) % 9), 4)  # 2 .. 8.4 kg
        y = round(0.8 * tc + 1.2 * kg + 5.0, 6)
        rid = f's2t{i}'
        tf = round(tc * 9 / 5 + 32, 6)
        lb = round(kg * 2.20462, 6)
        old.append({'id': rid, 'split': 'train', 'x': [tc, kg], 'y': y})
        new.append({'id': rid, 'split': 'train', 'x': [tf, lb], 'y': y})
    for j, (tc, kg) in enumerate([(-3.0, 0.5), (-1.0, 3.0), (0.5, 5.0), (1.5, 7.0), (2.5, 8.5), (3.0, 1.5)]):
        y = round(0.8 * tc + 1.2 * kg + 5.0, 6)
        rid = f's2h{j}'
        tf = round(tc * 9 / 5 + 32, 6)
        lb = round(kg * 2.20462, 6)
        hold_old.append([tc, kg])
        hold_new.append([tf, lb])
        old.append({'id': rid, 'split': 'holdout', 'x': [tc, kg], 'y': y})
        new.append({'id': rid, 'split': 'holdout', 'x': [tf, lb], 'y': y})
    return old, new, hold_old, hold_new


def scenario_s3_rows():
    """S3：旧两列 甲=2q+1、乙=3q-2 均由新列 q 线性合成。"""
    old, new, hold = [], [], []
    for i in range(14):
        q = round(((i * 7) % 11 - 5) * 0.4, 4)
        a = round(2 * q + 1, 4)
        b = round(3 * q - 2, 4)
        y = round(1.5 * a + 2.5 * b + 0.3, 6)
        rid = f's3t{i}'
        old.append({'id': rid, 'split': 'train', 'x': [a, b], 'y': y})
        new.append({'id': rid, 'split': 'train', 'x': [q], 'y': y})
    for j, q in enumerate([-2.2, -1.1, 0.0, 0.9, 1.8, 2.5]):
        a = round(2 * q + 1, 4)
        b = round(3 * q - 2, 4)
        y = round(1.5 * a + 2.5 * b + 0.3, 6)
        rid = f's3h{j}'
        hold.append(([a, b], [q]))
        old.append({'id': rid, 'split': 'holdout', 'x': [a, b], 'y': y})
        new.append({'id': rid, 'split': 'holdout', 'x': [q], 'y': y})
    return old, new, hold


def scenario_s4_rows(carries_missing):
    """S4：旧特征 [主信号, 漂移]；漂移关系缺失。

    训练漂移在 [-1,1] 伪均匀，留出漂移整体平移到 15~18（分布不同）。
    carries_missing=False：新第二列是与漂移无关的「杂讯」；
    carries_missing=True ：新第二列 drift_new 是漂移的仿射新单位
        drift_old = 2.5 * drift_new + 3（契约中不给定，需数据补全）。
    """
    old, new, hold_pairs = [], [], []
    for i in range(16):
        sig = round(1.0 + 0.25 * i, 4)
        drift = round(h01(i) * 2 - 1, 4)
        y = round(2 * sig + 4 * drift + 1.0, 6)
        rid = f's4t{i}'
        old.append({'id': rid, 'split': 'train', 'x': [sig, drift], 'y': y})
        extra = round((drift - 3.0) / 2.5, 6) if carries_missing else round(h01(i, 7), 4)
        new.append({'id': rid, 'split': 'train', 'x': [sig, extra], 'y': y})
    for j in range(8):
        sig = round(1.0 + 0.3 * j, 4)
        drift = round(15 + ((j * 29) % 7) * 0.5, 4)
        y = round(2 * sig + 4 * drift + 1.0, 6)
        rid = f's4h{j}'
        extra = round((drift - 3.0) / 2.5, 6) if carries_missing else round(((j * 41) % 13) / 13.0, 4)
        old_x = [sig, drift]
        new_x = [sig, extra]
        hold_pairs.append((old_x, new_x))
        old.append({'id': rid, 'split': 'holdout', 'x': old_x, 'y': y})
        new.append({'id': rid, 'split': 'holdout', 'x': new_x, 'y': y})
    return old, new, hold_pairs


# ---------------------------------------------------------------------------
# 四个情形
# ---------------------------------------------------------------------------

def run_s1(cli, rep):
    tag = 'S1 特征重排'
    old_rows, new_rows, hold = scenario_s1_rows()
    old_ds = cli.call('dataset', features=['f1', 'f2'], rows=old_rows)
    new_ds = cli.call('dataset', features=['f2', 'f1'], rows=new_rows)
    old_art, _ = train_artifact(cli, 'node-s1', old_ds['id'], rounds=40, rate=0.06)
    rel = [{'old': 'f1', 'terms': [{'new': 'f1', 'coef': 1.0}]},
           {'old': 'f2', 'terms': [{'new': 'f2', 'coef': 1.0}]}]
    plan = cli.call('contract_plan', artifact=old_art['id'], dataset=new_ds['id'], relations=rel)
    ex = next(c for c in plan['candidates'] if c['id'] == 'exact')
    rep.check(tag, '关系完整覆盖旧特征', plan['coverage']['complete'] is True)
    rep.check(tag, '配对 20 行（14 训练/6 留出）', plan['pairs']['matched'] == 20
              and plan['pairs']['holdout'] == 6, json.dumps(plan['pairs'], ensure_ascii=False))
    hmax = ex['preservation']['holdout']['max_abs']
    rep.check(tag, '精确迁移后留出预测最大偏差 < 1e-9', hmax < 1e-9, f'max_abs={hmax:.3e}')
    ow, ob = old_art['model']['weights'], old_art['model']['bias']
    rep.check(tag, '新权重按新列顺序置换 [w_f2,w_f1]',
              math.isclose(ex['model']['weights'][0], ow[1], rel_tol=1e-12)
              and math.isclose(ex['model']['weights'][1], ow[0], rel_tol=1e-12),
              f"new={ex['model']['weights']} old={ow}")
    ws = cli.call('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                  relations=rel, decision='exact')['artifact']
    rep.check(tag, '新制品绑定新数据身份', ws['dataset'] == new_ds['id']
              and ws['source_artifact'] == old_art['id'] and ws['kind'] == 'contract-warmstart')
    # 同一留出样本：旧制品按旧顺序向量、新制品按新顺序向量，预测一致
    oi = cli.call('infer', artifact=old_art['id'], vectors=[hold[0]])['predictions'][0]
    ni = cli.call('infer', artifact=ws['id'], vectors=[[hold[0][1], hold[0][0]]])['predictions'][0]
    rep.check(tag, 'infer 跨契约同样本预测一致', math.isclose(oi, ni, rel_tol=1e-12, abs_tol=1e-10),
              f'old={oi:.12f} new={ni:.12f}')
    ev_old = cli.call('evaluate', artifact=old_art['id'])['mse']
    ev_new = cli.call('evaluate', artifact=ws['id'])['mse']
    rep.check(tag, '新旧制品各自留出 MSE 一致', math.isclose(ev_old, ev_new, rel_tol=1e-10),
              f'old_mse={ev_old:.9f} new_mse={ev_new:.9f}')
    run = successor_train(cli, ws['id'], 'node-s1', rounds=2)
    rep.check(tag, '后继恢复运行绑定新数据集并完成 2 轮',
              run['status'] == 'complete' and run['plan']['dataset'] == new_ds['id'],
              f"run={run['id']} dataset={run['plan']['dataset'][:12]}")
    # 旧制品仍可推理/评估
    rep.check(tag, '旧制品继续推理', cli.call('infer', artifact=old_art['id'], vectors=[hold[1]])['predictions'] != [])
    return {'scenario': 'S1_reorder', 'holdout_max_abs': hmax, 'old_mse': ev_old, 'new_mse': ev_new,
            'new_artifact': ws['id']}


def run_s2(cli, rep):
    tag = 'S2 单位变换+偏移'
    old_rows, new_rows, hold_old, hold_new = scenario_s2_rows()
    old_ds = cli.call('dataset', features=['温度C', '负载kg'], rows=old_rows)
    new_ds = cli.call('dataset', features=['温度F', '负载lb'], rows=new_rows)
    old_art, _ = train_artifact(cli, 'node-s2', old_ds['id'], rounds=60, rate=0.03)
    rel = [{'old': '温度C', 'offset': -160.0 / 9.0,
            'terms': [{'new': '温度F', 'coef': 5.0 / 9.0}]},
           {'old': '负载kg', 'offset': 0.0,
            'terms': [{'new': '负载lb', 'coef': 1.0 / 2.20462}]}]
    plan = cli.call('contract_plan', artifact=old_art['id'], dataset=new_ds['id'], relations=rel)
    ex = next(c for c in plan['candidates'] if c['id'] == 'exact')
    hmax = ex['preservation']['holdout']['max_abs']
    rep.check(tag, '带偏移单位换算仍精确保持（max<1e-7）', hmax < 1e-7, f'max_abs={hmax:.3e}')
    ow, ob = old_art['model']['weights'], old_art['model']['bias']
    wf_exp, wlb_exp = ow[0] * 5.0 / 9.0, ow[1] / 2.20462
    b_exp = ob + ow[0] * (-160.0 / 9.0)
    ws = cli.call('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                  relations=rel, decision='exact')['artifact']
    rep.check(tag, '新权重=旧权重×单位系数（可复算）',
              math.isclose(ws['model']['weights'][0], wf_exp, rel_tol=1e-12)
              and math.isclose(ws['model']['weights'][1], wlb_exp, rel_tol=1e-12),
              f"got={ws['model']['weights']} exp={[wf_exp, wlb_exp]}")
    rep.check(tag, '新偏置含常数偏移项 b+w_C*(-160/9)（可复算）',
              math.isclose(ws['model']['bias'], b_exp, rel_tol=1e-12, abs_tol=1e-9),
              f"got={ws['model']['bias']:.10f} exp={b_exp:.10f}")
    rep.check(tag, '忽略偏移会产生显著偏置差（偏移语义有效）',
              abs(ws['model']['bias'] - ob) > 1.0, f'Δbias={ws["model"]["bias"] - ob:.4f}')
    oi = cli.call('infer', artifact=old_art['id'], vectors=[hold_old[2]])['predictions'][0]
    ni = cli.call('infer', artifact=ws['id'], vectors=[hold_new[2]])['predictions'][0]
    rep.check(tag, '跨单位同样本预测一致', math.isclose(oi, ni, rel_tol=1e-10, abs_tol=1e-8),
              f'old={oi:.10f} new={ni:.10f}')
    rep.check(tag, '制品内保存推导依据（A/c/步骤）',
              ws['derivation']['steps'][0]['new'] == '温度F'
              and abs(ws['contract']['A'][0][0] - 5.0 / 9.0) < 1e-15
              and abs(ws['contract']['c'][0] + 160.0 / 9.0) < 1e-12)
    return {'scenario': 'S2_units_offset', 'holdout_max_abs': hmax,
            'new_weights': ws['model']['weights'], 'new_bias': ws['model']['bias'],
            'expected_bias': b_exp, 'new_artifact': ws['id']}


def run_s3(cli, rep):
    tag = 'S3 多旧列共用一新列'
    old_rows, new_rows, hold = scenario_s3_rows()
    old_ds = cli.call('dataset', features=['甲列', '乙列'], rows=old_rows)
    new_ds = cli.call('dataset', features=['共享q'], rows=new_rows)
    old_art, _ = train_artifact(cli, 'node-s3', old_ds['id'], rounds=60, rate=0.02)
    rel = [{'old': '甲列', 'offset': 1.0, 'terms': [{'new': '共享q', 'coef': 2.0}]},
           {'old': '乙列', 'offset': -2.0, 'terms': [{'new': '共享q', 'coef': 3.0}]}]
    plan = cli.call('contract_plan', artifact=old_art['id'], dataset=new_ds['id'], relations=rel)
    ex = next(c for c in plan['candidates'] if c['id'] == 'exact')
    hmax = ex['preservation']['holdout']['max_abs']
    rep.check(tag, '两旧列→一新列契约完整且精确保持（max<1e-8）', hmax < 1e-8, f'max_abs={hmax:.3e}')
    ow, ob = old_art['model']['weights'], old_art['model']['bias']
    wq_exp = 2 * ow[0] + 3 * ow[1]
    b_exp = ob + ow[0] * 1.0 + ow[1] * (-2.0)
    ws = cli.call('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                  relations=rel, decision='exact')['artifact']
    rep.check(tag, '新模型宽度收窄为 1（单新列）', len(ws['model']['weights']) == 1)
    rep.check(tag, '共享列权重=2w_甲+3w_乙（可复算）',
              math.isclose(ws['model']['weights'][0], wq_exp, rel_tol=1e-12),
              f"got={ws['model']['weights'][0]:.10f} exp={wq_exp:.10f}")
    rep.check(tag, '偏置合并两列常数项', math.isclose(ws['model']['bias'], b_exp, rel_tol=1e-12),
              f"got={ws['model']['bias']:.10f} exp={b_exp:.10f}")
    (old_x, new_x) = hold[3]
    oi = cli.call('infer', artifact=old_art['id'], vectors=[old_x])['predictions'][0]
    ni = cli.call('infer', artifact=ws['id'], vectors=[new_x])['predictions'][0]
    rep.check(tag, '合成输入同样本预测一致', math.isclose(oi, ni, rel_tol=1e-10, abs_tol=1e-8),
              f'old={oi:.10f} new={ni:.10f}')
    run = successor_train(cli, ws['id'], 'node-s3', rounds=2)
    rep.check(tag, '宽度 1 的新契约上恢复训练成功并绑定新数据集',
              run['status'] == 'complete' and run['plan']['dataset'] == new_ds['id'])
    return {'scenario': 'S3_shared_column', 'holdout_max_abs': hmax,
            'new_weight_q': ws['model']['weights'][0], 'expected': wq_exp,
            'new_bias': ws['model']['bias'], 'new_artifact': ws['id']}


def run_s4a(cli, rep):
    tag = 'S4a 缺关系+分布偏移·拒绝'
    old_rows, new_rows, hold_pairs = scenario_s4_rows(carries_missing=False)
    old_ds = cli.call('dataset', features=['主信号', '漂移'], rows=old_rows)
    new_ds = cli.call('dataset', features=['信号新', '杂讯'], rows=new_rows)
    old_art, _ = train_artifact(cli, 'node-s4a', old_ds['id'], rounds=60, rate=0.05)
    rel = [{'old': '主信号', 'offset': 0.0, 'terms': [{'new': '信号新', 'coef': 1.0}]}]
    cap = 0.01
    plan = cli.call('contract_plan', artifact=old_art['id'], dataset=new_ds['id'],
                    relations=rel, tolerance=cap, cap_metric='mse')
    rep.check(tag, '分析判定关系不完整', plan['coverage']['complete'] is False)
    missing_names = [m['old'] for m in plan['coverage']['missing']]
    rep.check(tag, '明确列出不可确定旧贡献「漂移」及其旧权重',
              missing_names == ['漂移'] and plan['coverage']['missing'][0]['old_weight'] != 0,
              json.dumps(plan['coverage']['missing'], ensure_ascii=False)[:300])
    caps = {c['id']: c['cap'] for c in plan['candidates'] if c['available']}
    drop_val = caps['drop']['value']
    fit_val = caps['fit_train']['value']
    rep.check(tag, '分布偏移使丢弃近似留出 MSE 远超上限', drop_val > 100 * cap,
              f'drop_holdout_mse={drop_val:.3g} cap={cap}')
    rep.check(tag, '无关新列下补全近似同样超上限', fit_val > 100 * cap,
              f'fit_holdout_mse={fit_val:.3g}')
    msg_drop = cli.expect_400('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                             relations=rel, decision='drop', tolerance=cap)
    rep.check(tag, '超上限的 drop 选择被服务拒绝（400 且说明上限）', '上限' in msg_drop, msg_drop[:160])
    msg_fit = cli.expect_400('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                              relations=rel, decision='fit', tolerance=cap)
    rep.check(tag, '超上限的 fit 选择被服务拒绝', '上限' in msg_fit, msg_fit[:160])
    rej = cli.call('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                   relations=rel, decision='reject', reason='漂移通道缺失且留出分布偏移，近似不可接受')
    rep.check(tag, '操作者显式拒绝并留审计记录', rej['decision'] == 'rejected'
              and rej['record']['decision'] == 'reject')
    ov = cli.overview()
    warm_for_old = [a for a in ov['artifacts']
                    if a.get('kind') == 'contract-warmstart' and a['source_artifact'] == old_art['id']]
    rep.check(tag, '拒绝后未生成任何新制品', warm_for_old == [])
    rep.check(tag, '拒绝事件进入事件序列',
              any(e['kind'] == 'contract_rejected' and e.get('source') == old_art['id']
                  for e in ov['events']))
    # 旧制品不受影响，继续评估与推理
    ev = cli.call('evaluate', artifact=old_art['id'])
    oi = cli.call('infer', artifact=old_art['id'], vectors=[hold_pairs[0][0]])['predictions'][0]
    rep.check(tag, '旧制品评估/推理继续可用', len(ev['rows']) == 8 and math.isfinite(ev['mse'])
              and math.isfinite(oi), f'old_holdout_mse={ev["mse"]:.4f}')
    return {'scenario': 'S4a_missing_shift_reject', 'missing': missing_names,
            'drop_mse': drop_val, 'fit_mse': fit_val, 'cap': cap,
            'old_artifact': old_art['id'], 'rejected': True}


def run_s4b(cli, rep):
    tag = 'S4b 缺关系+偏移·上限内补全接受'
    old_rows, new_rows, hold_pairs = scenario_s4_rows(carries_missing=True)
    old_ds = cli.call('dataset', features=['主信号', '漂移'], rows=old_rows)
    new_ds = cli.call('dataset', features=['信号新', '漂移新'], rows=new_rows)
    old_art, _ = train_artifact(cli, 'node-s4b', old_ds['id'], rounds=60, rate=0.05)
    rel = [{'old': '主信号', 'offset': 0.0, 'terms': [{'new': '信号新', 'coef': 1.0}]}]
    cap = 1e-6
    plan = cli.call('contract_plan', artifact=old_art['id'], dataset=new_ds['id'],
                    relations=rel, tolerance=cap, cap_metric='mse')
    rep.check(tag, '仍报告「漂移」贡献不可由契约确定',
              [m['old'] for m in plan['coverage']['missing']] == ['漂移'])
    caps = {c['id']: c['cap'] for c in plan['candidates'] if c['available']}
    rep.check(tag, 'drop 在偏移留出上仍超上限（对照）', caps['drop']['within'] is False,
              f"drop_mse={caps['drop']['value']:.3g}")
    fit_cand = next(c for c in plan['candidates'] if c['id'] == 'fit_train')
    rep.check(tag, '配对训练补全在留出上限内（仿射关系跨分布不变）',
              fit_cand['cap']['within'] is True and fit_cand['cap']['value'] < cap,
              f"fit_mse={fit_cand['cap']['value']:.3e}")
    ws_resp = cli.call('warmstart', artifact=old_art['id'], dataset=new_ds['id'],
                       relations=rel, decision='fit', tolerance=cap)
    ws = ws_resp['artifact']
    rep.check(tag, '显式接受 fit 近似并生成新制品', ws_resp['decision'] == 'fit_train'
              and ws['kind'] == 'contract-warmstart'
              and ws['transfer_strategy'] == 'fit_train'
              and ws['dataset'] == new_ds['id'])
    hmax = next(c for c in ws_resp['analysis']['candidates'] if c['id'] == 'fit_train')['preservation']['holdout']['max_abs']
    rep.check(tag, '接受的近似在偏移留出上与旧预测偏差 < 1e-7', hmax < 1e-7, f'max_abs={hmax:.3e}')
    old_x, new_x = hold_pairs[3]
    oi = cli.call('infer', artifact=old_art['id'], vectors=[old_x])['predictions'][0]
    ni = cli.call('infer', artifact=ws['id'], vectors=[new_x])['predictions'][0]
    rep.check(tag, '补全新制品对偏移留出样本保持旧预测', math.isclose(oi, ni, rel_tol=1e-9, abs_tol=1e-7),
              f'old={oi:.10f} new={ni:.10f} diff={ni-oi:.2e}')
    run = successor_train(cli, ws['id'], 'node-s4b', rounds=2)
    rep.check(tag, '补全新制品的后继运行绑定新数据身份并完成',
              run['status'] == 'complete' and run['plan']['dataset'] == new_ds['id'])
    ev = cli.call('evaluate', artifact=ws['id'])
    rep.check(tag, '新制品在新留出上评估成功', len(ev['rows']) == 8 and math.isfinite(ev['mse']),
              f'new_holdout_mse={ev["mse"]:.4f}')
    return {'scenario': 'S4b_missing_shift_fit_accept', 'fit_holdout_mse': fit_cand['cap']['value'],
            'fit_holdout_max_abs': hmax, 'new_artifact': ws['id'], 'new_bias': ws['model']['bias']}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    report = Report()
    evidence = []
    with tempfile.TemporaryDirectory() as folder:
        service = server(str(Path(folder) / 'contract.sqlite3'), 0)
        service.RequestHandlerClass.log_message = lambda self, *a, **k: None
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        cli = Client(f'http://127.0.0.1:{service.server_port}/api/berth/')
        try:
            print('== S1 特征重排 ==')
            evidence.append(run_s1(cli, report))
            print('== S2 单位变换（含常数偏移）==')
            evidence.append(run_s2(cli, report))
            print('== S3 多个旧列共用一个新列 ==')
            evidence.append(run_s3(cli, report))
            print('== S4a 一列关系缺失 + 训练/留出分布不同（拒绝路径）==')
            evidence.append(run_s4a(cli, report))
            print('== S4b 缺关系但新列携带仿射信息（上限内补全接受）==')
            evidence.append(run_s4b(cli, report))

            ov = cli.overview()
            ws_artifacts = [a['id'] for a in ov['artifacts'] if a.get('kind') == 'contract-warmstart']
            # S4a/S4b 的旧数据集与训练完全相同，内容寻址使旧制品去重为同一个；
            # 故制品总数 = 4 个不同旧制品（S1/S2/S3/S4 共用）+ 4 个跨契约新制品。
            report.check('总览', '4 个跨契约新制品已登记，旧制品内容寻址保留（S4a/S4b 共用旧制品）',
                          len(ws_artifacts) == 4 and len(ov['artifacts']) == 8,
                          f'warmstart={len(ws_artifacts)} total={len(ov["artifacts"])}')
            report.check('总览', '契约决策审计记录 5 条（1 拒绝 + 4 接受）',
                          len(ov['contract_decisions']) == 5,
                          json.dumps([(d['decision'], d.get('strategy')) for d in ov['contract_decisions']],
                                     ensure_ascii=False))
        finally:
            service.shutdown()
            service.server_close()
            thread.join()

    summary = {'passed': not report.failed,
               'checks_total': len(report.checks),
               'checks_failed': len(report.failed),
               'evidence': evidence,
               'failures': [c for c in report.failed]}
    print('\n' + json.dumps(summary, ensure_ascii=False, indent=2))
    if report.failed:
        print(f'\n{len(report.failed)} 项验证失败', file=sys.stderr)
        return 1
    print(f'\n全部 {len(report.checks)} 项检查通过：四情形跨契约热启动行为符合要求。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
