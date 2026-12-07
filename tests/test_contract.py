"""跨输入契约热启动的库级断言套件（不依赖 HTTP）。

运行：``python3 -m tests.test_contract``（或 ``python3 tests/test_contract.py``）。

覆盖：重排精确迁移与身份绑定、单位+偏移与矩阵/简写两种契约写法、多旧列共用
一新列、缺关系时的不可确定贡献报告、留出上限闸门（拒绝/接受）、OLS 补全跨
分布偏移恢复、幂等、旧制品不受影响以及全部主要领域校验错误。
"""

import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from berth.storage import Store
from berth import datasets as D
from berth import nodes as N
from berth import runs as R
from berth import leases as L
from berth import submission as S
from berth import barrier as B
from berth import artifacts as A
from berth import recovery as RC
from berth import evaluation as E
from berth import contract as C
from berth.errors import DomainError

CHECKS = []


def check(name, cond, detail=''):
    CHECKS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f' — {detail}' if detail and not cond else ''))
    return bool(cond)


class World:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, 't.db'))
        self.node_seq = 0
        self.art_seq = 0

    def call(self, fn, body, write=True):
        return self.store.perform(lambda s: fn(s, body), write=write)

    def mutate(self, fn):
        return self.store.perform(fn)

    def dataset(self, features, rows):
        return self.call(D.register, {'features': features, 'rows': rows})

    def train(self, ds_id, rounds=25, rate=0.08):
        self.node_seq += 1
        node = f'node{self.node_seq}'
        self.call(N.register, {'name': node, 'capacity': 1000})
        run = self.call(R.create, {'dataset': ds_id, 'rounds': rounds, 'rate': rate,
                                    'shard_size': 1000})
        for _ in range(rounds):
            claim = self.call(L.claim, {'run': run['id'], 'node': node, 'ttl': 1000})
            self.call(S.submit, {'run': run['id'], 'node': node,
                                  'shard': claim['id'], 'attempt': claim['attempt']})
            run = self.call(B.commit, {'run': run['id']})
        return self.call(A.save, {'run': run['id']}), run

    def inject_artifact(self, ds, model, aid=None, round_=3):
        self.art_seq += 1
        aid = aid or f'ARTFIX{self.art_seq}'

        def fn(state):
            art = {'id': aid, 'kind': 'standard', 'dataset': ds['id'], 'round': round_,
                   'plan': {'dataset': ds['id'], 'rounds': 5, 'rate': 0.1, 'shard_size': 10},
                   'model': model}
            state['artifacts'][aid] = art
            return art

        return self.mutate(fn)

    def plan(self, body):
        return self.call(C.plan_action, body, write=False)

    def warm(self, body):
        return self.call(C.warmstart, body)

    def decisions(self):
        return self.store.perform(lambda s: s.get('contract_decisions', []), write=False)

    def artifact_count(self):
        return self.store.perform(lambda s: len(s['artifacts']), write=False)

    def expect_domain(self, fn, body, *fragments):
        try:
            self.call(fn, body)
        except DomainError as exc:
            msg = str(exc)
            check(f'领域拒绝包含 {fragments or ()}', all(f in msg for f in fragments), msg)
            return msg
        check(f'领域拒绝 {fragments or body.get("decision")}', False, '未抛出 DomainError')
        return None

    def close(self):
        self.tmp.cleanup()


def linear_rows(n_train, n_hold, features_fn, target_fn, prefix='r'):
    rows = []
    for i in range(n_train):
        x = features_fn(i, 'train')
        rows.append({'id': f'{prefix}t{i}', 'split': 'train', 'x': x, 'y': target_fn(x)})
    for j in range(n_hold):
        x = features_fn(j, 'holdout')
        rows.append({'id': f'{prefix}h{j}', 'split': 'holdout', 'x': x, 'y': target_fn(x)})
    return rows


def test_reorder_and_binding(w):
    print('== T1 特征重排 + 身份绑定 + 后继运行 ==')
    rows = linear_rows(
        12, 5,
        lambda i, sp: [round(0.5 * i - 3, 4), round(0.7 * ((i * 3) % 7) - 1.4, 4)] if sp == 'train'
        else [round(0.4 * i + 1, 4), round(0.6 * ((i * 2) % 5) - 1, 4)],
        lambda x: round(1.5 * x[0] - 2.0 * x[1] + 0.7, 6), prefix='t1')
    old_ds = w.dataset(['a', 'b'], rows)
    old_art, _ = w.train(old_ds['id'])
    new_rows = [{**r, 'x': [r['x'][1], r['x'][0]]} for r in rows]
    new_ds = w.dataset(['b', 'a'], new_rows)
    rel = [{'old': 'a', 'terms': [{'new': 'a', 'coef': 1.0}]},
           {'old': 'b', 'terms': [{'new': 'b', 'coef': 1.0}]}]
    plan = w.plan({'artifact': old_art['id'], 'dataset': new_ds['id'], 'relations': rel})
    exact = next(c for c in plan['candidates'] if c['id'] == 'exact')
    check('契约完整', plan['coverage']['complete'] is True)
    check('配对 17 行', plan['pairs']['matched'] == 17 and plan['pairs']['holdout'] == 5)
    check('重排精确保持 max_abs < 1e-12',
          exact['preservation']['holdout']['max_abs'] < 1e-12,
          str(exact['preservation']['holdout']))
    ow = old_art['model']['weights']
    check('权重按新列序置换',
          math.isclose(exact['model']['weights'][0], ow[1], rel_tol=1e-12)
          and math.isclose(exact['model']['weights'][1], ow[0], rel_tol=1e-12))
    resp = w.warm({'artifact': old_art['id'], 'dataset': new_ds['id'],
                   'relations': rel, 'decision': 'exact'})
    ws = resp['artifact']
    check('新制品类型/来源/数据身份',
          ws['kind'] == 'contract-warmstart' and ws['dataset'] == new_ds['id']
          and ws['source_artifact'] == old_art['id'] and ws['round'] == 0)
    check('新制品计划绑定新数据集', ws['plan']['dataset'] == new_ds['id'])
    # 幂等：同样请求返回同一制品
    again = w.warm({'artifact': old_art['id'], 'dataset': new_ds['id'],
                    'relations': rel, 'decision': 'exact'})
    check('同内容热启动幂等', again.get('idempotent') is True and again['artifact']['id'] == ws['id'])
    # 评估一致性
    m_old = w.call(E.evaluate, {'artifact': old_art['id']})['mse']
    m_new = w.call(E.evaluate, {'artifact': ws['id']})['mse']
    check('新旧制品留出 MSE 一致', math.isclose(m_old, m_new, rel_tol=1e-10), f'{m_old} vs {m_new}')
    # 恢复后继运行并真实提交一轮
    run = w.call(RC.restore, {'artifact': ws['id'], 'rounds': 1})
    check('恢复运行绑定新数据集且继承迁移权重',
          run['plan']['dataset'] == new_ds['id'] and run['model'] == ws['model']
          and run['parent'] == ws['id'])
    claim = w.call(L.claim, {'run': run['id'], 'node': 'node1', 'ttl': 1000})
    w.call(S.submit, {'run': run['id'], 'node': 'node1', 'shard': claim['id'],
                      'attempt': claim['attempt']})
    done = w.call(B.commit, {'run': run['id']})
    check('后继运行在新契约上完成一轮并进入 complete',
          done['status'] == 'complete' and done['completed'] == 1)
    # 旧制品原样可用
    ev_old = w.call(E.evaluate, {'artifact': old_art['id']})
    inf_old = w.call(__import__('berth.inference', fromlist=['infer']).infer,
                     {'artifact': old_art['id'], 'vectors': [rows[12]['x']]})
    check('旧制品评估与推理不受热启动影响',
          len(ev_old['rows']) == 5 and math.isfinite(ev_old['mse'])
          and math.isfinite(inf_old['predictions'][0]))


def test_unit_offset_forms(w):
    print('== T2 单位变换+偏移：矩阵写法与简写写法等价 ==')
    old_rows = linear_rows(
        8, 4,
        lambda i, sp: [round(-2 + 0.3 * i, 4), round(2 + 0.8 * ((i * 5) % 9), 4)] if sp == 'train'
        else [round(-3 + 1.2 * i, 4), round(1 + 2 * i, 4)],
        lambda x: round(0.8 * x[0] + 1.2 * x[1] + 5.0, 6), prefix='t2')
    old_ds = w.dataset(['温度C', '负载kg'], old_rows)
    old_art = w.inject_artifact(old_ds, {'weights': [0.8, 1.2], 'bias': 5.0})
    new_rows = [{'id': r['id'], 'split': r['split'],
                 'x': [round(r['x'][0] * 9 / 5 + 32, 6), round(r['x'][1] * 2.20462, 6)],
                 'y': r['y']} for r in old_rows]
    new_ds = w.dataset(['温度F', '负载lb'], new_rows)
    matrix_body = {'artifact': old_art['id'], 'dataset': new_ds['id'],
                   'matrix': [[5 / 9, 0.0], [0.0, 1 / 2.20462]],
                   'offsets': [-160 / 9, 0.0]}
    plan = w.plan(matrix_body)
    exact = next(c for c in plan['candidates'] if c['id'] == 'exact')
    check('矩阵形式判定完整', plan['coverage']['complete'] is True)
    check('矩阵迁移权重可复算',
          math.isclose(exact['model']['weights'][0], 0.8 * 5 / 9, rel_tol=1e-12)
          and math.isclose(exact['model']['weights'][1], 1.2 / 2.20462, rel_tol=1e-12))
    check('矩阵迁移偏置含偏移项',
          math.isclose(exact['model']['bias'], 5.0 + 0.8 * (-160 / 9), rel_tol=1e-12))
    check('单位+偏移精确保持 max_abs < 1e-7',
          exact['preservation']['holdout']['max_abs'] < 1e-7,
          str(exact['preservation']['holdout']))
    resp = w.warm({**matrix_body, 'decision': 'exact'})
    ws_matrix = resp['artifact']
    # 简写关系写法（old/new/coef/offset）规范化后应得到同一内容制品
    shorthand = {'artifact': old_art['id'], 'dataset': new_ds['id'], 'decision': 'exact',
                 'relations': [
                     {'old': '温度C', 'new': '温度F', 'coef': 5 / 9, 'offset': -160 / 9},
                     {'old': '负载kg', 'new': '负载lb', 'coef': 1 / 2.20462, 'offset': 0.0}]}
    again = w.warm(shorthand)
    check('矩阵与简写关系产生同一制品（规范化一致 + 幂等）',
          again.get('idempotent') is True and again['artifact']['id'] == ws_matrix['id'])


def test_shared_column(w):
    print('== T3 多个旧列共用一个新列 ==')
    old_rows, new_rows = [], []
    qs_train = [round(((i * 7) % 11 - 5) * 0.4, 4) for i in range(10)]
    for i, q in enumerate(qs_train):
        a, b = round(2 * q + 1, 4), round(3 * q - 2, 4)
        y = round(1.5 * a + 2.5 * b + 0.3, 6)
        old_rows.append({'id': f't3t{i}', 'split': 'train', 'x': [a, b], 'y': y})
        new_rows.append({'id': f't3t{i}', 'split': 'train', 'x': [q], 'y': y})
    for j, q in enumerate([-2.2, -1.1, 0.0, 1.8, 2.5]):
        a, b = round(2 * q + 1, 4), round(3 * q - 2, 4)
        y = round(1.5 * a + 2.5 * b + 0.3, 6)
        old_rows.append({'id': f't3h{j}', 'split': 'holdout', 'x': [a, b], 'y': y})
        new_rows.append({'id': f't3h{j}', 'split': 'holdout', 'x': [q], 'y': y})
    old_ds = w.dataset(['甲', '乙'], old_rows)
    old_art = w.inject_artifact(old_ds, {'weights': [1.5, 2.5], 'bias': 0.3})
    new_ds = w.dataset(['q'], new_rows)
    rel = [{'old': '甲', 'offset': 1.0, 'terms': [{'new': 'q', 'coef': 2.0}]},
           {'old': '乙', 'offset': -2.0, 'terms': [{'new': 'q', 'coef': 3.0}]}]
    plan = w.plan({'artifact': old_art['id'], 'dataset': new_ds['id'], 'relations': rel})
    exact = next(c for c in plan['candidates'] if c['id'] == 'exact')
    check('多对一契约完整', plan['coverage']['complete'] is True)
    check('单新列权重=2*w甲+3*w乙',
          math.isclose(exact['model']['weights'][0], 2 * 1.5 + 3 * 2.5, rel_tol=1e-12),
          str(exact['model']))
    check('偏置合并常数 0.3+1.5*1+2.5*(-2)',
          math.isclose(exact['model']['bias'], 0.3 + 1.5 - 5.0, rel_tol=1e-12))
    check('多对一精确保持 max_abs < 1e-9',
          exact['preservation']['holdout']['max_abs'] < 1e-9)
    ws = w.warm({'artifact': old_art['id'], 'dataset': new_ds['id'],
                 'relations': rel, 'decision': 'exact'})['artifact']
    check('新制品宽度为 1 且绑定新数据集',
          len(ws['model']['weights']) == 1 and ws['dataset'] == new_ds['id'])


def test_missing_gate_and_fit(w):
    print('== T4 缺关系 + 分布偏移：不可确定报告/上限闸门/拒绝/补全接受 ==')
    old_rows = []
    for i in range(10):
        sig = round(1.0 + 0.25 * i, 4)
        drift = round(((i * 37) % 101) / 101.0 * 2 - 1, 4)
        old_rows.append({'id': f't4t{i}', 'split': 'train', 'x': [sig, drift],
                         'y': round(2 * sig + 4 * drift + 1, 6)})
    hold = []
    for j in range(6):
        sig = round(1.0 + 0.3 * j, 4)
        drift = round(15 + ((j * 29) % 7) * 0.5, 4)
        hold.append((sig, drift))
        old_rows.append({'id': f't4h{j}', 'split': 'holdout', 'x': [sig, drift],
                         'y': round(2 * sig + 4 * drift + 1, 6)})
    old_ds = w.dataset(['sig', 'drift'], old_rows)
    old_art = w.inject_artifact(old_ds, {'weights': [2.0, 4.0], 'bias': 1.0})
    rel = [{'old': 'sig', 'terms': [{'new': 'sig_new', 'coef': 1.0}]}]

    # 新数据集 A：第二列与 drift 无关
    new_a = []
    for r in old_rows:
        idx = int(r['id'][-1])
        noise = round(((idx * 53) % 17) / 17.0, 4)
        new_a.append({'id': r['id'], 'split': r['split'], 'x': [r['x'][0], noise], 'y': r['y']})
    ds_a = w.dataset(['sig_new', 'noise'], new_a)
    plan = w.plan({'artifact': old_art['id'], 'dataset': ds_a['id'],
                   'relations': rel, 'tolerance': 0.01})
    check('判定不完整', plan['coverage']['complete'] is False)
    check('缺失贡献逐项说明（drift, w=4）',
          [m['old'] for m in plan['coverage']['missing']] == ['drift']
          and plan['coverage']['missing'][0]['old_weight'] == 4.0)
    drop = next(c for c in plan['candidates'] if c['id'] == 'drop')
    fit = next(c for c in plan['candidates'] if c['id'] == 'fit_train')
    check('drop 留出误差因偏移巨大且超上限',
          drop['cap']['within'] is False and drop['cap']['value'] > 100,
          f"drop={drop['cap']['value']}")
    check('无关列下 fit 同样超上限', fit['cap']['within'] is False and fit['cap']['value'] > 100)
    before = w.artifact_count()
    w.expect_domain(C.warmstart,
                    {'artifact': old_art['id'], 'dataset': ds_a['id'], 'relations': rel,
                     'decision': 'drop', 'tolerance': 0.01}, '上限')
    w.expect_domain(C.warmstart,
                    {'artifact': old_art['id'], 'dataset': ds_a['id'], 'relations': rel,
                     'decision': 'fit', 'tolerance': 0.01}, '上限')
    rej = w.warm({'artifact': old_art['id'], 'dataset': ds_a['id'], 'relations': rel,
                  'decision': 'reject', 'reason': '分布偏移不可接受'})
    check('拒绝返回 rejected', rej['decision'] == 'rejected')
    check('拒绝未生成制品', w.artifact_count() == before)
    decs = w.decisions()
    check('拒绝审计落库', any(d['decision'] == 'reject' for d in decs))

    # 新数据集 B：drift_new 是缺失通道的仿射新单位 drift_old = 2.5*drift_new + 3
    new_b = []
    for r in old_rows:
        dn = round((r['x'][1] - 3.0) / 2.5, 6)
        new_b.append({'id': r['id'], 'split': r['split'], 'x': [r['x'][0], dn], 'y': r['y']})
    ds_b = w.dataset(['sig_new', 'drift_new'], new_b)
    plan_b = w.plan({'artifact': old_art['id'], 'dataset': ds_b['id'],
                     'relations': rel, 'tolerance': 1e-6})
    fit_b = next(c for c in plan_b['candidates'] if c['id'] == 'fit_train')
    drop_b = next(c for c in plan_b['candidates'] if c['id'] == 'drop')
    check('对照：drop 仍超上限', drop_b['cap']['within'] is False)
    check('fit 跨分布偏移精确补全且在上限内',
          fit_b['cap']['within'] is True and fit_b['preservation']['holdout']['max_abs'] < 1e-8,
          f"mse={fit_b['cap']['value']} max={fit_b['preservation']['holdout']['max_abs']}")
    resp = w.warm({'artifact': old_art['id'], 'dataset': ds_b['id'], 'relations': rel,
                   'decision': 'fit', 'tolerance': 1e-6})
    ws = resp['artifact']
    check('接受 fit 生成绑定新数据的制品',
          resp['decision'] == 'fit_train' and ws['dataset'] == ds_b['id']
          and ws['transfer_strategy'] == 'fit_train')
    # 期望补全模型：sig 权重仍 2；drift_new 权重 4*2.5=10；偏置 1+4*3=13
    check('补全权重/偏置符合仿射恢复',
          math.isclose(ws['model']['weights'][1], 10.0, rel_tol=1e-8, abs_tol=1e-6)
          and math.isclose(ws['model']['bias'], 13.0, rel_tol=1e-8, abs_tol=1e-6),
          str(ws['model']))
    check('接受审计落库', any(d['decision'] == 'accept' and d.get('strategy') == 'fit_train'
                              for d in w.decisions()))
    # 旧制品评估不受影响（注入模型恰为生成式，MSE 极小）
    ev = w.call(E.evaluate, {'artifact': old_art['id']})
    check('旧制品留出评估仍可用且误差很小', len(ev['rows']) == 6 and ev['mse'] < 1e-6,
          f"mse={ev['mse']}")


def test_validation(w):
    print('== T5 输入校验与错误路径 ==')
    rows = linear_rows(4, 2, lambda i, sp: [float(i), 1.0], lambda x: x[0] + x[1], prefix='t5')
    ds = w.dataset(['a', 'b'], rows)
    art = w.inject_artifact(ds, {'weights': [1.0, 1.0], 'bias': 0.0})
    w.expect_domain(C.plan_action, {'artifact': 'NOPE', 'dataset': ds['id'], 'relations': []}, '制品不存在')
    w.expect_domain(C.plan_action, {'artifact': art['id'], 'dataset': 'NOPE', 'relations': []}, '新数据集不存在')
    w.expect_domain(C.plan_action,
                    {'artifact': art['id'], 'dataset': ds['id'],
                     'relations': [{'old': 'zzz', 'terms': []}]}, '不存在')
    w.expect_domain(C.plan_action,
                    {'artifact': art['id'], 'dataset': ds['id'],
                     'relations': [{'old': 'a', 'terms': [{'new': 'zzz', 'coef': 1}]}]}, '不存在')
    w.expect_domain(C.plan_action,
                    {'artifact': art['id'], 'dataset': ds['id'],
                     'relations': [{'old': 'a', 'terms': []}, {'old': 'a', 'terms': []}]}, '重复')
    w.expect_domain(C.plan_action,
                    {'artifact': art['id'], 'dataset': ds['id'], 'relations': [],
                     'cap_metric': 'bogus'}, '上限口径')
    w.expect_domain(C.warmstart,
                    {'artifact': art['id'], 'dataset': ds['id'], 'relations': [],
                     'decision': 'bogus'}, 'decision')
    # 全缺失关系下要求 exact 被拒
    w.expect_domain(C.warmstart,
                    {'artifact': art['id'], 'dataset': ds['id'], 'relations': [],
                     'decision': 'exact'}, '无法精确')
    # 关系类型错误
    w.expect_domain(C.plan_action,
                    {'artifact': art['id'], 'dataset': ds['id'], 'relations': 123}, '列表')
    # 缺 artifact 字段
    w.expect_domain(C.plan_action, {'dataset': ds['id']}, '制品不存在')


def main():
    w = World()
    try:
        test_reorder_and_binding(w)
        test_unit_offset_forms(w)
        test_shared_column(w)
        test_missing_gate_and_fit(w)
        test_validation(w)
    finally:
        w.close()
    failed = [n for n, ok in CHECKS if not ok]
    print(f'\n共 {len(CHECKS)} 项断言，失败 {len(failed)} 项。')
    if failed:
        print('失败项：', failed)
        return 1
    print('tests/test_contract.py 全部通过。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
