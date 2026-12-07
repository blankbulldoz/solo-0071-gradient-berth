"""轮中制品（部分片梯度续算）端到端验证。

运行：`python3 -m examples.partial_checkpoint`

覆盖任务要求的三类场景与兼容性：
1. 不等长片（15 行、片大小 4 → 4/4/4/3）下，部分片已提交、部分在领取/待发时
   保存轮中制品，恢复后保留有效梯度、重算其余片，全轮梯度与未中断执行逐分量
   严格相等（相同行集合 + 相同轮初权重）。
2. 已提交片结果比预算更大（宽特征数据集、预算取最小结果字节数减一）时，
   超大片不嵌入制品、明确标记 recompute，恢复后全部重算且数值仍严格一致；
   另验证混合预算只纳入放得下的片并给出 saved/recompute 区分。
3. 原节点旧领取在新运行并行期间迟到提交到旧运行：旧运行不受恢复影响、迟到
   提交按原尝试身份成功，且同一节点可在新运行中领取（新谱系不继承旧独占）。
4. 旧轮边界制品的保存/恢复/留出评估/预测行为不变；制品在 SQLite 重启后仍可恢复。
"""

import http.server
import json
import math
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

from berth.server import server
from berth.storage import Store
from berth import datasets as ds_mod
from berth import nodes as node_mod
from berth import runs as run_mod
from berth import leases as lease_mod
from berth import submission as submit_mod
from berth import barrier
from berth import artifacts as art_mod
from berth.errors import DomainError

# 安静化 HTTP 服务的访问日志（验证脚本自己打印结论）。
http.server.BaseHTTPRequestHandler.log_message = lambda self, fmt, *args: None


class HttpFailure(Exception):
    def __init__(self, code, payload):
        self.code = code
        self.payload = payload
        super().__init__(f'HTTP {code}: {payload}')


def make_http_client(base):
    def call(action, **payload):
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload else None
        req = urllib.request.Request(
            base + action, data=data,
            headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode('utf-8')
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {'error': raw}
            raise HttpFailure(exc.code, payload) from None

    def reject(action, **payload):
        try:
            call(action, **payload)
        except HttpFailure as exc:
            assert exc.code == 400, f'期待 400 领域拒绝，实际 {exc.code}: {exc.payload}'
            return exc.payload.get('error')
        raise AssertionError(f'期待 {action} 被领域规则拒绝，但调用成功')

    def overview():
        with urllib.request.urlopen(base + 'overview', timeout=30) as resp:
            return json.loads(resp.read().decode('utf-8'))

    return call, reject, overview


class DirectService:
    """进程内直接驱动领域事务，作为“未中断执行”的数值金标准。"""

    def __init__(self, path):
        self.store = Store(path)

    def act(self, action, body):
        return self.store.perform(lambda state: action(state, body))

    def drive_all(self, run_id, node):
        done = []
        while True:
            try:
                shard = self.act(lease_mod.claim, {'run': run_id, 'node': node, 'ttl': 100})
            except DomainError:
                break
            self.act(submit_mod.submit, {
                'run': run_id, 'shard': shard['id'],
                'node': shard['lease']['node'], 'attempt': shard['attempt']})
            done.append(shard['id'])
        return done


def dataset_rows(width, n_train, seed=0):
    rows = []
    for i in range(n_train):
        rows.append({
            'id': f't{seed}{i:02d}', 'split': 'train',
            'x': [((i + j * 2) % 7) / 7.0 + 0.01 * j for j in range(width)],
            'y': 0.7 * i + 1.3,
        })
    for j in range(2):
        rows.append({
            'id': f'h{seed}{j}', 'split': 'holdout',
            'x': [0.2 + 0.1 * j + 0.03 * k for k in range(width)],
            'y': 2.0 + j,
        })
    return rows


def max_grad_diff(actual, expected):
    diffs = [abs(a - b) for a, b in zip(actual['weight'], expected['weight'])]
    diffs += [abs(actual['bias'] - expected['bias']), abs(actual['loss'] - expected['loss'])]
    return max(diffs)


def assert_gradient_matches(actual, expected, label, report):
    assert actual['n'] == expected['n'], (label, 'n mismatch')
    assert actual['weight'] == expected['weight'], f'{label}: 权重梯度非严格相等'
    assert actual['bias'] == expected['bias'], f'{label}: 偏置梯度非严格相等'
    assert actual['loss'] == expected['loss'], f'{label}: 损失梯度非严格相等'
    report[label] = {'exact_equal': True, 'max_abs_diff': max_grad_diff(actual, expected)}


def http_drive_remaining(call, run_id, node, shard_ids=None):
    """顺序领取并提交指定（或全部待发）片；返回提交的分片 id。"""
    submitted = []
    while True:
        try:
            shard = call('claim', run=run_id, node=node, ttl=100)
        except HttpFailure as exc:
            if exc.code == 400 and '待发' in str(exc.payload):
                break
            raise
        if shard_ids is not None and shard['id'] not in shard_ids:
            # 不应发生：调用方按计划驱动；防御性报错。
            raise AssertionError(f'领取到非预期分片 {shard["id"]}')
        call('submit', run=run_id, shard=shard['id'],
             node=shard['lease']['node'], attempt=shard['attempt'])
        submitted.append(shard['id'])
        if shard_ids is not None and set(submitted) == set(shard_ids):
            break
    return submitted


def run_verification():
    report = {'checks': [], 'scenarios': {}}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        db_path = str(folder / 'berth-cp.sqlite3')

        # ---------- 未中断金标准：同一数据/计划，全程无制品无切换 ----------
        ref = DirectService(str(folder / 'reference.sqlite3'))
        rows3 = dataset_rows(width=3, n_train=15, seed=0)
        d3_ref = ref.act(ds_mod.register, {'features': ['a', 'b', 'c'], 'rows': rows3})
        ref.act(node_mod.register, {'name': '梭', 'capacity': 100})
        ref_run = ref.act(run_mod.create,
                          {'dataset': d3_ref['id'], 'rounds': 2, 'rate': 0.05, 'shard_size': 4})
        ref.drive_all(ref_run['id'], '梭')
        ref_commit = ref.act(barrier.commit, {'run': ref_run['id']})
        g_ref = ref_commit['history'][0]['gradient']
        m_ref = ref_commit['model']
        ref_shard_result = {s['id']: s['result'] for s in ref_commit['history'][0]['shards']}
        assert g_ref['n'] == 15

        # 宽特征金标准（预算超大片场景）
        rows8 = dataset_rows(width=8, n_train=10, seed=9)
        d8_ref = ref.act(ds_mod.register,
                         {'features': [f'f{k}' for k in range(8)], 'rows': rows8})
        ref.act(node_mod.register, {'name': '宽', 'capacity': 100})
        ref_w = ref.act(run_mod.create,
                        {'dataset': d8_ref['id'], 'rounds': 1, 'rate': 0.03, 'shard_size': 3})
        ref.drive_all(ref_w['id'], '宽')
        ref_w_commit = ref.act(barrier.commit, {'run': ref_w['id']})
        g_w_ref = ref_w_commit['history'][0]['gradient']

        # ---------- 主服务（HTTP + 线程） ----------
        service = server(db_path, 0)
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{service.server_port}/api/berth/'
        call, reject, overview = make_http_client(base)
        try:
            d3 = call('dataset', features=['a', 'b', 'c'], rows=rows3)
            assert d3['id'] == d3_ref['id'], '同一数据契约应得到同一数据集指纹'
            call('node', name='梭', capacity=100)
            run1 = call('run', dataset=d3['id'], rounds=2, rate=0.05, shard_size=4)
            R1 = run1['id']
            assert [s['id'] for s in run1['shards']] == ['1.1', '1.2', '1.3', '1.4']
            assert [len(s['rows']) for s in run1['shards']] == [4, 4, 4, 3], '不等长片 4/4/4/3'
            report['scenarios']['unequal_shards'] = [len(s['rows']) for s in run1['shards']]

            # 1.1、1.2 已提交；1.3 领取在途（保留给迟到提交）；1.4 待发。
            s1 = call('claim', run=R1, node='梭', ttl=100)
            r1 = call('submit', run=R1, node='梭', shard=s1['id'], attempt=s1['attempt'])
            s2 = call('claim', run=R1, node='梭', ttl=100)
            r2 = call('submit', run=R1, node='梭', shard=s2['id'], attempt=s2['attempt'])
            s3 = call('claim', run=R1, node='梭', ttl=100)
            assert s3['id'] == '1.3' and s3['status'] == 'leased'

            # ===== 场景一：无预算（全部已得梯度保留）的轮中制品 =====
            art_full = call('artifact', run=R1, partial=True)
            p = art_full['partial']
            assert art_full['kind'] == 'partial_round'
            assert art_full['round'] == 0 and p['round'] == 1
            assert p['budget'] is None
            assert p['saved_shards'] == ['1.1', '1.2'], p['saved_shards']
            assert p['recompute_shards'] == []
            assert p['pending_shards'] == ['1.3', '1.4']
            assert p['used_bytes'] == art_mod.result_bytes(r1['result']) + art_mod.result_bytes(r2['result'])
            # 内容寻址：同一状态同一请求重复保存得到同一制品。
            assert call('artifact', run=R1, partial=True)['id'] == art_full['id']
            # 原入口默认语义不变：轮中有尝试时普通保存仍被拒绝。
            err = reject('artifact', run=R1)
            assert '轮次边界' in err
            report['checks'].append('partial_artifact_saved_full_and_legacy_reject')

            # ===== 混合预算：只放得下一个结果，分类必须明确 =====
            size1 = art_mod.result_bytes(r1['result'])
            size2 = art_mod.result_bytes(r2['result'])
            mixed_budget = min(size1, size2)
            art_mixed = call('artifact', run=R1, partial=True, budget=mixed_budget)
            pm = art_mixed['partial']
            assert pm['used_bytes'] <= mixed_budget
            assert len(pm['saved_shards']) == 1, pm
            saved_id = pm['saved_shards'][0]
            saved_entry = next(e for e in pm['shards'] if e['id'] == saved_id)
            assert saved_entry['preservation'] == 'saved'
            assert saved_entry['result_bytes'] <= mixed_budget
            assert pm['used_bytes'] == sum(
                e['result_bytes'] for e in pm['shards'] if e['preservation'] == 'saved')
            deferred_done = [e['id'] for e in pm['shards'] if e['preservation'] == 'recompute']
            assert deferred_done == [sid for sid in ('1.1', '1.2') if sid != saved_id]
            report['scenarios']['mixed_budget'] = {
                'budget_bytes': mixed_budget,
                'result_bytes': {'1.1': size1, '1.2': size2},
                'saved': pm['saved_shards'], 'recompute': pm['recompute_shards'],
            }

            rest_mixed = call('restore', artifact=art_mixed['id'], rounds=2)
            RM = rest_mixed['id']
            assert rest_mixed['round'] == 1
            preserved = {s['id']: s for s in rest_mixed['shards'] if s['status'] == 'done'}
            assert sorted(preserved) == pm['saved_shards']
            for sid, sh in preserved.items():
                assert sh['preserved'] is True and sh['lease'] is None
            # 新谱系用同一节点继续（旧运行 1.3 仍被梭领取）——按运行隔离忙闲。
            http_drive_remaining(call, RM, '梭')
            commit_mixed = call('commit', run=RM)
            assert_gradient_matches(commit_mixed['history'][0]['gradient'], g_ref,
                                    'mixed_budget_restored_round', report['scenarios'])
            assert commit_mixed['model']['weights'] == m_ref['weights']

            # ===== 恢复全量保留制品 → RA =====
            rest_full = call('restore', artifact=art_full['id'], rounds=2)
            RA = rest_full['id']
            assert RA != R1
            by = {s['id']: s for s in rest_full['shards']}
            assert by['1.1']['status'] == 'done' and by['1.1']['preserved'] is True
            assert by['1.2']['status'] == 'done' and by['1.2']['preserved'] is True
            assert by['1.1']['result'] == r1['result'] and by['1.2']['result'] == r2['result']
            assert by['1.3']['status'] == 'waiting' and by['1.3']['attempt'] == 0 and by['1.3']['lease'] is None
            assert by['1.4']['status'] == 'waiting' and by['1.4']['result'] is None
            assert rest_full['model'] == {'weights': [0.0, 0.0, 0.0], 'bias': 0.0}
            assert rest_full['resume']['embedded_shards'] == ['1.1', '1.2']
            assert set(rest_full['resume']['to_compute_shards']) == {'1.3', '1.4'}
            report['checks'].append('restore_reuses_valid_gradients_and_drops_leases')

            # ===== 场景三：旧节点迟到提交 ‖ 新运行并行 =====
            late = {}
            sync_barrier = threading.Barrier(2)

            def old_node_late_submit():
                sync_barrier.wait(timeout=15)
                try:
                    late['shard'] = call(
                        'submit', run=R1, shard=s3['id'],
                        node=s3['lease']['node'], attempt=s3['attempt'])
                except Exception as exc:  # noqa: BLE001 - 记录给主线程断言
                    late['error'] = repr(exc)

            worker = threading.Thread(target=old_node_late_submit, daemon=True)
            worker.start()
            sync_barrier.wait(timeout=15)
            # 与旧迟到提交同时：新运行用同一节点领取 1.3（旧领取仍在旧运行有效）。
            n13 = call('claim', run=RA, node='梭', ttl=100)
            assert n13['id'] == '1.3' and n13['lease']['node'] == '梭'
            n13r = call('submit', run=RA, shard='1.3', node='梭', attempt=n13['attempt'])
            n14 = call('claim', run=RA, node='梭', ttl=100)
            assert n14['id'] == '1.4'
            n14r = call('submit', run=RA, shard='1.4', node='梭', attempt=n14['attempt'])
            worker.join(timeout=15)
            assert not worker.is_alive(), '旧节点迟到提交线程未结束'
            assert 'error' not in late, f"旧运行迟到提交失败: {late.get('error')}"
            assert late['shard']['id'] == '1.3' and late['shard']['status'] == 'done'
            # 迟到结果是旧运行按同一轮初权重、同一行集合算出的有效梯度。
            assert late['shard']['result'] == ref_shard_result['1.3']
            report['scenarios']['parallel_late_submit'] = {
                'old_run': R1, 'new_run': RA, 'late_shard': '1.3',
                'late_attempt': s3['attempt'], 'new_recomputed': ['1.3', '1.4'],
                'threaded': True,
            }

            commit_new = call('commit', run=RA)
            assert_gradient_matches(commit_new['history'][0]['gradient'], g_ref,
                                    'parallel_new_run_round', report['scenarios'])
            assert commit_new['model'] == m_ref

            # 操作者决定旧运行继续：领取旧 1.4 并提交，旧轮同样归约出一致梯度。
            o14 = call('claim', run=R1, node='梭', ttl=100)
            assert o14['id'] == '1.4'
            call('submit', run=R1, shard='1.4', node='梭', attempt=o14['attempt'])
            commit_old = call('commit', run=R1)
            assert_gradient_matches(commit_old['history'][0]['gradient'], g_ref,
                                   'old_run_continued_round', report['scenarios'])
            assert commit_old['history'][0]['gradient']['weight'] == \
                commit_new['history'][0]['gradient']['weight']
            report['checks'].append('parallel_late_submit_and_old_run_continues')

            # ===== 场景二：已提交片结果比预算更大（宽特征 + 极小预算） =====
            d8 = call('dataset', features=[f'f{k}' for k in range(8)], rows=rows8)
            assert d8['id'] == d8_ref['id']
            call('node', name='宽', capacity=100)
            rw = call('run', dataset=d8['id'], rounds=1, rate=0.03, shard_size=3)
            RW = rw['id']
            assert [len(s['rows']) for s in rw['shards']] == [3, 3, 3, 1]
            w1 = call('claim', run=RW, node='宽', ttl=100)
            wr1 = call('submit', run=RW, node='宽', shard=w1['id'], attempt=w1['attempt'])
            w2 = call('claim', run=RW, node='宽', ttl=100)
            wr2 = call('submit', run=RW, node='宽', shard=w2['id'], attempt=w2['attempt'])
            w3 = call('claim', run=RW, node='宽', ttl=100)  # 仍在领取
            assert w3['id'] == '1.3'
            big_sizes = [art_mod.result_bytes(wr1['result']), art_mod.result_bytes(wr2['result'])]
            over_budget = min(big_sizes) - 1
            assert all(size > over_budget for size in big_sizes), '测试前提：两片结果均大于预算'
            # 走扩展的 checkpoint 入口与 budget 别名。
            art_big = call('checkpoint', run=RW, max_result_bytes=over_budget)
            pb = art_big['partial']
            assert pb['budget'] == over_budget and pb['used_bytes'] == 0
            assert pb['saved_shards'] == []
            assert pb['recompute_shards'] == ['1.1', '1.2']
            assert pb['pending_shards'] == ['1.3', '1.4']
            assert all('result' not in e for e in pb['shards']), '超预算结果不得嵌入制品'
            report['scenarios']['oversize_shard_budget'] = {
                'result_bytes': dict(zip(['1.1', '1.2'], big_sizes)),
                'budget_bytes': over_budget,
                'saved': pb['saved_shards'], 'recompute': pb['recompute_shards'],
            }
            rest_big = call('restore', artifact=art_big['id'], rounds=1)
            RB = rest_big['id']
            assert all(s['status'] == 'waiting' and s['result'] is None for s in rest_big['shards'])
            http_drive_remaining(call, RB, '宽')
            commit_big = call('commit', run=RB)
            assert commit_big['status'] == 'complete'
            assert_gradient_matches(commit_big['history'][0]['gradient'], g_w_ref,
                                    'oversize_budget_all_recomputed', report['scenarios'])
            report['checks'].append('oversize_committed_shard_deferred_and_recomputed')

            # ===== 兼容性：旧轮边界制品 + 评估 + 预测 + 旧恢复契约 =====
            rb_run = call('run', dataset=d3['id'], rounds=1, rate=0.05, shard_size=2)
            RB0 = rb_run['id']
            driven = http_drive_remaining(call, RB0, '梭')
            assert len(driven) == 8 and len(d3['rows'][0:15]) == 15
            commit_b = call('commit', run=RB0)
            assert commit_b['status'] == 'complete'
            art_boundary = call('artifact', run=RB0)  # 不带任何续算字段 = 原入口
            assert 'partial' not in art_boundary and 'kind' not in art_boundary
            assert art_boundary['round'] == 1 and art_boundary['model'] == commit_b['model']
            err = reject('restore', artifact=art_boundary['id'], rounds=1)
            assert '目标轮次' in err
            rest_boundary = call('restore', artifact=art_boundary['id'], rounds=2)
            assert rest_boundary['round'] == 2 and 'resume' not in rest_boundary
            assert rest_boundary['model'] == commit_b['model']
            evaluated = call('evaluate', artifact=art_boundary['id'])
            h0 = next(r for r in rows3 if r['id'] == 'h00')
            inferred = call('infer', artifact=art_boundary['id'], vectors=[h0['x']])
            assert math.isclose(inferred['predictions'][0], evaluated['rows'][0]['prediction'],
                                rel_tol=0, abs_tol=1e-12)
            assert math.isfinite(evaluated['mse'])
            report['checks'].append('legacy_boundary_artifact_evaluate_infer_restore_ok')

            # 轮中制品的模型本身（轮初权重）也可直接评估/预测。
            eval_partial = call('evaluate', artifact=art_full['id'])
            assert len(eval_partial['rows']) == 2 and math.isfinite(eval_partial['mse'])
            report['checks'].append('partial_artifact_also_evaluable')

            overview_before = overview()
            artifact_ids = {a['id'] for a in overview_before['artifacts']}
            assert {art_full['id'], art_mixed['id'], art_big['id'], art_boundary['id']} <= artifact_ids

            service.shutdown()
            service.server_close()
            thread.join(timeout=15)
        finally:
            try:
                service.shutdown()
            except Exception:
                pass

        # ===== 重启持久化：新进程/新 Store 打开同一 SQLite 文件后恢复轮中制品 =====
        service2 = server(db_path, 0)
        thread2 = threading.Thread(target=service2.serve_forever, daemon=True)
        thread2.start()
        base2 = f'http://127.0.0.1:{service2.server_port}/api/berth/'
        call2, reject2, overview2 = make_http_client(base2)
        try:
            ov = overview2()
            ids_after = {a['id'] for a in ov['artifacts']}
            assert art_full['id'] in ids_after and art_big['id'] in ids_after
            rest_r = call2('restore', artifact=art_full['id'])  # rounds 省略 → 计划总轮数 2
            assert rest_r['round'] == 1 and rest_r['resume']['embedded_shards'] == ['1.1', '1.2']
            RA2 = rest_r['id']
            http_drive_remaining(call2, RA2, '梭')
            commit_r = call2('commit', run=RA2)
            assert_gradient_matches(commit_r['history'][0]['gradient'], g_ref,
                                    'after_restart_restore', report['scenarios'])
            report['checks'].append('sqlite_restart_partial_artifact_restore_ok')
            service2.shutdown()
            service2.server_close()
            thread2.join(timeout=15)
        finally:
            try:
                service2.shutdown()
            except Exception:
                pass

    report['ok'] = True
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print('PARTIAL_CHECKPOINT_VERIFY_OK')


if __name__ == '__main__':
    run_verification()
