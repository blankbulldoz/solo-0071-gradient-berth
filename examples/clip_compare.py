"""逐样本梯度裁剪：相同五个样本在片长 2 / 5 下的对照与全链路验证。

运行：``python3 -m examples.clip_compare``

场景（所有数值均为真实 CPU 浮点计算，经 HTTP 走完整事务服务）：

* 同一数据集、同一五个训练样本，其中 ``big`` 的逐样本梯度范数约 447，
  且方向与其余四个样本（梯度均在负权/负偏置象限）相反（正权/正偏置象限）。
* 分别建立 ``shard_size=2``（拆成 2、2、1 三片）与 ``shard_size=5``（单片）
  的裁剪计划，阈值 10、证据预算 2；另建不裁剪的旧计划作原样对照。
* 断言：裁剪后片长 2 与片长 5 的全轮更新完全一致；不裁剪结果等于未裁剪
  参考归约且被 ``big`` 主导翻转方向；证据含裁剪行数、前后范数范围与行标识；
  小预算下明细被截断但任意样本可经 ``clip_recompute`` 复算实际裁剪。
* 再验证暂停/继续（暂停期间禁止时钟推进与领取）、小证据预算（1 行）、
  轮次制品保存、从制品恢复并把裁剪计划带到后继运行继续训练到完成，
  以及关闭服务后 SQLite 快照仍含全部裁剪证据。
"""

import json
import math
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

from berth.server import server
from berth.storage import Store

# 安静一点：脚本自己打印报告，不打印 HTTP 访问日志。
import http.server
http.server.BaseHTTPRequestHandler.log_message = lambda self, fmt, *args: None

FEATURES = ['x']
CAP = 10.0
RATE = 0.1
ROWS = [
    {'id': 'a1', 'split': 'train', 'x': [1.0], 'y': 1.0},
    {'id': 'a2', 'split': 'train', 'x': [2.0], 'y': 1.0},
    {'id': 'a3', 'split': 'train', 'x': [1.0], 'y': 2.0},
    {'id': 'a4', 'split': 'train', 'x': [3.0], 'y': 1.0},
    {'id': 'big', 'split': 'train', 'x': [2.0], 'y': -100.0},
    {'id': 'h1', 'split': 'holdout', 'x': [1.0], 'y': 1.5},
    {'id': 'h2', 'split': 'holdout', 'x': [2.0], 'y': 2.0},
]
TRAIN = [r for r in ROWS if r['split'] == 'train']


def norm_of(gw, gb):
    return math.sqrt(gw * gw + gb * gb)


def reference_round(rows, w, b, cap=None, rate=None):
    """独立参考实现：逐样本梯度（权+偏置同一向量）-> 可选裁剪 -> 等权平均。"""
    per = []
    sum_w = sum_b = 0.0
    for row in rows:
        e = b + w * row['x'][0] - row['y']
        gw = 2.0 * e * row['x'][0]
        gb = 2.0 * e
        norm = norm_of(gw, gb)
        scale = 1.0
        clipped = False
        if cap is not None and norm > cap:
            scale = cap / norm
            gw *= scale
            gb *= scale
            clipped = True
        sum_w += gw
        sum_b += gb
        per.append({'id': row['id'], 'norm_before': norm, 'norm_after': norm_of(gw, gb)
                    if clipped else norm, 'scale': scale, 'clipped': clipped,
                    'gw': gw, 'gb': gb})
    n = len(rows)
    grad_w, grad_b = sum_w / n, sum_b / n
    result = {'grad_w': grad_w, 'grad_b': grad_b, 'rows': per}
    if rate is not None:
        result['model_w'] = w - rate * grad_w
        result['model_b'] = b - rate * grad_b
    return result


def close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)


def main():
    with tempfile.TemporaryDirectory() as folder:
        db_path = Path(folder) / 'clip-compare.sqlite3'
        service = server(str(db_path), 0)
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{service.server_port}/api/berth/'

        def call(action, **payload):
            data = json.dumps(payload).encode() if payload else None
            req = urllib.request.Request(
                base + action, data=data,
                headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req) as response:
                return json.load(response)

        def expect_400(action, **payload):
            try:
                call(action, **payload)
            except urllib.error.HTTPError as exc:
                assert exc.code == 400, f'{action} 应被拒绝，实际 {exc.code}'
                return json.loads(exc.read().decode())
            raise AssertionError(f'{action} 应被领域规则拒绝')

        def submit_all(run_id, node='裁节点'):
            """按当前待发分片顺序领取并提交，最后提交轮次屏障。"""
            while True:
                overview = call('overview')
                run = next(r for r in overview['runs'] if r['id'] == run_id)
                waiting = [s for s in run['shards'] if s['status'] == 'waiting']
                if not waiting:
                    return call('commit', run=run_id)
                shard = call('claim', run=run_id, node=node, ttl=100)
                call('submit', run=run_id, node=shard['lease']['node'],
                     shard=shard['id'], attempt=shard['attempt'])

        report = []
        try:
            dataset = call('dataset', features=FEATURES, rows=ROWS)
            dsid = dataset['id']
            call('node', name='裁节点', capacity=5)

            # ---------- 1) 相同五样本：片长 2 vs 5，同一裁剪策略 ----------
            run_s2 = call('run', dataset=dsid, rounds=1, rate=RATE,
                          shard_size=2, clip_norm=CAP, evidence_limit=2)
            run_s5 = call('run', dataset=dsid, rounds=1, rate=RATE,
                          shard_size=5, clip_norm=CAP, evidence_limit=2)
            run_plain = call('run', dataset=dsid, rounds=1, rate=RATE,
                             shard_size=2)  # 旧计划：不带任何裁剪字段

            committed_s2 = submit_all(run_s2['id'])
            committed_s5 = submit_all(run_s5['id'])
            committed_plain = submit_all(run_plain['id'])

            ev_s2 = committed_s2['history'][0]['clipping']
            ev_s5 = committed_s5['history'][0]['clipping']
            grad_s2 = committed_s2['history'][0]['gradient']
            grad_s5 = committed_s5['history'][0]['gradient']
            grad_plain = committed_plain['history'][0]['gradient']

            ref_raw = reference_round(TRAIN, 0.0, 0.0)
            ref_clip = reference_round(TRAIN, 0.0, 0.0, cap=CAP, rate=RATE)

            # 旧计划结果与未裁剪参考归约一致，且历史中不出现裁剪证据。
            assert 'clipping' not in committed_plain['history'][0]
            assert close(grad_plain['weight'][0], ref_raw['grad_w']), grad_plain
            assert close(grad_plain['bias'], ref_raw['grad_b']), grad_plain
            assert close(committed_plain['model']['weights'][0], -RATE * ref_raw['grad_w'])
            assert close(committed_plain['model']['bias'], -RATE * ref_raw['grad_b'])
            assert committed_plain['plan'] == {
                'id': committed_plain['plan']['id'], 'dataset': dsid,
                'rounds': 1, 'rate': RATE, 'shard_size': 2}

            # 片长 2 与片长 5 的裁剪全轮梯度、更新模型逐位一致（与分片边界无关）。
            assert grad_s2 == grad_s5, (grad_s2, grad_s5)
            assert committed_s2['model'] == committed_s5['model']
            assert close(grad_s2['weight'][0], ref_clip['grad_w'], 1e-10)
            assert close(grad_s2['bias'], ref_clip['grad_b'], 1e-10)
            assert close(committed_s2['model']['weights'][0], ref_clip['model_w'], 1e-10)
            assert close(committed_s2['model']['bias'], ref_clip['model_b'], 1e-10)

            # 裁剪确实落在 big 上，且把被翻转的更新方向拉回多数样本方向。
            assert ev_s2['clipped_count'] == 1 and ev_s5['clipped_count'] == 1
            big_ref = next(r for r in ref_clip['rows'] if r['id'] == 'big')
            assert close(ev_s2['clipped_norm_before']['max'], big_ref['norm_before'])
            assert close(ev_s2['clipped_norm_after']['max'], CAP, 1e-9)
            assert close(committed_plain['model']['weights'][0], -7.68, 1e-12)
            assert committed_s2['model']['weights'][0] > 0  # 与普通样本同向

            # 证据：行数/范围/标识/预算截断。
            assert ev_s2['total'] == 5
            assert ev_s2['evidence_budget'] == 2 and ev_s2['evidence_saved'] == 2
            assert ev_s2['truncated'] is True
            assert [r['id'] for r in ev_s2['rows']] == ['big', 'a4']  # 范数降序 top2
            assert ev_s2['rows'][0]['clipped'] is True
            assert ev_s2['rows'][0]['shard'] == '1.3'   # 片长2：big 单独在第 3 片
            assert ev_s5['rows'][0]['shard'] == '1.1'   # 片长5：唯一一片
            assert close(ev_s2['norm_before']['min'], 2.8284271247461903, 1e-12)
            assert close(ev_s2['norm_before']['max'], 447.2135954999579, 1e-12)
            assert ev_s2['clipped_norm_before']['min'] == ev_s2['clipped_norm_before']['max']

            # 任意指定样本复算：预算内的 big 与预算外的 a1 都能精确复现实际裁剪。
            rc_big = call('clip_recompute', run=run_s2['id'], round=1, sample='big')
            assert rc_big['clipped'] is True
            assert close(rc_big['norm_before'], big_ref['norm_before'], 1e-12)
            assert close(rc_big['norm_after'], CAP, 1e-9)
            assert close(rc_big['vector_after'][0], big_ref['gw'], 1e-10)
            assert close(rc_big['vector_after'][1], big_ref['gb'], 1e-10)
            rc_a1 = call('recompute_clip', run=run_s2['id'], round=1, sample_id='a1')
            assert rc_a1['clipped'] is False and close(rc_a1['norm_before'], 2.8284271247461903)
            rc_missing = expect_400('clip_recompute', run=run_s2['id'], round=1, sample='nope')
            assert '样本标识不存在' in rc_missing['error']

            report.append(('片长 2 vs 5（同五样本，cap=%s）' % CAP, {
                '未裁剪旧计划_更新w_b': [round(committed_plain['model']['weights'][0], 6),
                                  round(committed_plain['model']['bias'], 6)],
                '裁剪_片长2_更新w_b': [round(committed_s2['model']['weights'][0], 6),
                                 round(committed_s2['model']['bias'], 6)],
                '裁剪_片长5_更新w_b': [round(committed_s5['model']['weights'][0], 6),
                                 round(committed_s5['model']['bias'], 6)],
                '两片长更新完全一致': committed_s2['model'] == committed_s5['model'],
                '裁剪行数': ev_s2['clipped_count'],
                '裁剪前范数范围': [round(ev_s2['norm_before']['min'], 4),
                            round(ev_s2['norm_before']['max'], 4)],
                '裁剪后范数范围': [round(ev_s2['norm_after']['min'], 4),
                            round(ev_s2['norm_after']['max'], 4)],
                '保存证据行': [r['id'] for r in ev_s2['rows']],
            }))

            # ---------- 2) 小预算 + 暂停恢复 + 制品后继续（同一运行） ----------
            bud = call('run', dataset=dsid, rounds=3, rate=RATE, shard_size=2,
                       clip_norm=CAP, evidence_limit=1)
            bid = bud['id']
            first = call('claim', run=bid, node='裁节点', ttl=100)
            assert first['id'] == '1.1'
            call('pause', run=bid)
            paused_clock = call('overview')['clock']
            err_clock = expect_400('advance', steps=1)
            err_claim = expect_400('claim', run=bid, node='裁节点', ttl=10)
            err_submit = expect_400('submit', run=bid, node=first['lease']['node'],
                                    shard=first['id'], attempt=first['attempt'])
            assert '暂停' in err_clock['error'] or '暂停运行' in err_clock['error']
            assert '不可推进' in err_claim['error']
            assert '不可推进' in err_submit['error']
            assert call('overview')['clock'] == paused_clock  # 暂停期间时钟未动
            call('resume', run=bid)
            call('submit', run=bid, node=first['lease']['node'],
                 shard=first['id'], attempt=first['attempt'])
            committed_b1 = submit_all(bid)  # 剩余两片 + 屏障（首轮）
            assert committed_b1['completed'] == 1 and committed_b1['status'] == 'running'
            ev_b1 = committed_b1['history'][0]['clipping']
            assert ev_b1['evidence_budget'] == 1 and ev_b1['evidence_saved'] == 1
            assert [r['id'] for r in ev_b1['rows']] == ['big']  # 小预算只留主导行
            assert ev_b1['truncated'] is True
            # 预算外样本同样可复算。
            rc_a2 = call('clip_recompute', run=bid, sample='a2')  # 默认最近完成轮=1
            assert rc_a2['round'] == 1 and rc_a2['clipped'] is False
            assert close(rc_a2['norm_before'], 4.47213595499958)

            # 轮次边界制品：裁剪策略随计划进入制品。
            artifact = call('artifact', run=bid)
            assert artifact['round'] == 1
            assert artifact['plan']['clip_norm'] == CAP
            assert artifact['plan']['evidence_limit'] == 1
            evaluated = call('evaluate', artifact=artifact['id'])
            inferred = call('infer', artifact=artifact['id'], vectors=[[2.0]])
            assert close(inferred['predictions'][0], evaluated['rows'][1]['prediction'])

            # 从制品恢复：新运行、固定数据契约、模型与轮号衔接，裁剪计划保留。
            restored = call('restore', artifact=artifact['id'], rounds=3)
            rid = restored['id']
            assert restored['round'] == 2 and restored['completed'] == 1
            assert restored['model'] == committed_b1['model']
            assert restored['plan']['clip_norm'] == CAP
            assert restored['plan']['evidence_limit'] == 1
            assert restored['parent'] == artifact['id']

            # 后继运行完成第 2、3 轮，逐轮独立参考核对。
            committed_r2 = submit_all(rid)
            ev_r2 = committed_r2['history'][0]['clipping']
            assert committed_r2['history'][0]['round'] == 2
            ref_r2 = reference_round(TRAIN, restored['model']['weights'][0],
                                     restored['model']['bias'], cap=CAP, rate=RATE)
            assert close(committed_r2['history'][0]['gradient']['weight'][0], ref_r2['grad_w'], 1e-9)
            assert close(committed_r2['history'][0]['gradient']['bias'], ref_r2['grad_b'], 1e-9)
            assert close(committed_r2['model']['weights'][0], ref_r2['model_w'], 1e-9)
            assert close(committed_r2['model']['bias'], ref_r2['model_b'], 1e-9)
            rc_r2_big = call('clip_recompute', run=rid, round=2, sample='big')
            assert rc_r2_big['clipped'] is True
            assert close(rc_r2_big['norm_after'], CAP, 1e-9)

            committed_r3 = submit_all(rid)
            assert committed_r3['status'] == 'complete' and committed_r3['completed'] == 3
            ev_r3 = committed_r3['history'][-1]['clipping']
            assert ev_r3['round'] == 3 and ev_r3['clipped_count'] >= 1
            rc_r3 = call('clip_recompute', run=rid, round=3, sample='a3')
            assert rc_r3['sample'] == 'a3'

            report.append(('小预算=1 + 暂停恢复 + 制品恢复续训', {
                '首轮证据保存行': [r['id'] for r in ev_b1['rows']],
                '首轮裁剪行数': ev_b1['clipped_count'],
                '制品': artifact['id'],
                '恢复运行': rid,
                '恢复后第2轮更新w_b': [round(committed_r2['model']['weights'][0], 6),
                                 round(committed_r2['model']['bias'], 6)],
                '最终完成轮': committed_r3['completed'],
                '第3轮裁剪行数': ev_r3['clipped_count'],
                '留出MSE': round(evaluated['mse'], 6),
            }))

            # ---------- 3) 关闭服务后重启读取同一 SQLite 快照 ----------
            service.shutdown()
            service.server_close()
            thread.join(timeout=10)
            reopened = Store(str(db_path))
            snapshot = reopened.perform(lambda state: state, write=False)
            run_ids = set(snapshot['runs'])
            assert {run_s2['id'], run_s5['id'], run_plain['id'], bid, rid} <= run_ids
            clips = snapshot.get('clip_evidence', {})
            assert f"{run_s2['id']}#1" in clips
            assert f"{run_s5['id']}#1" in clips
            assert f"{bid}#1" in clips
            assert f"{rid}#2" in clips and f"{rid}#3" in clips
            assert len(clips) == 5
            report.append(('SQLite 重启快照', {'持久化裁剪证据轮次': sorted(clips)}))

        finally:
            try:
                service.shutdown()
                service.server_close()
            except Exception:
                pass

        print('=' * 72)
        print('梯舱 · 逐样本梯度裁剪验证报告（相同五样本，cap=%s，rate=%s）' % (CAP, RATE))
        print('=' * 72)
        for title, payload in report:
            print(f'\n■ {title}')
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        print('\n' + '=' * 72)
        print('CLIP_COMPARE_OK：片长2/5一致、旧计划原样、证据预算与任意样本复算、')
        print('暂停恢复、制品后继续运行、SQLite 持久化全部通过。')
        print('=' * 72)


if __name__ == '__main__':
    main()
