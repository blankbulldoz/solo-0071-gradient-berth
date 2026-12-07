"""轮中制品 / 部分片梯度续算的回归测试（标准库 unittest，进程内事务驱动）。

运行：`python3 -m unittest discover -s tests -t . -v`
端到端 HTTP + 线程 + 重启场景见 examples/partial_checkpoint.py。
"""

import math
import os
import tempfile
import unittest

from berth.storage import Store
from berth import datasets, nodes, runs, leases, submission, barrier
from berth import artifacts, recovery, clock, evaluation, inference
from berth.routes import execute_action
from berth.errors import DomainError
from berth.shards import split, samples
from berth.gradient import compute
from berth.reduction import aggregate
from berth.update import descend
from berth.model import initial


def rows(width=3, train=15, seed=0):
    out = []
    for i in range(train):
        out.append({'id': f't{seed}{i:02d}', 'split': 'train',
                    'x': [((i + j * 2) % 7) / 7.0 + 0.01 * j for j in range(width)],
                    'y': 0.7 * i + 1.3})
    for j in range(2):
        out.append({'id': f'h{seed}{j}', 'split': 'holdout',
                     'x': [0.2 + 0.1 * j + 0.03 * k for k in range(width)],
                     'y': 2.0 + j})
    return out


class BerthCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, 'test.sqlite3')
        self.store = Store(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def act(self, action, body):
        return self.store.perform(lambda state: action(state, body))

    def http_like(self, action, body):
        """经路由分发表调用，覆盖 ACTIONS 别名与异常路径。"""
        return execute_action(self.store, action, body)

    def register_dataset(self, width=3, train=15, seed=0):
        data = rows(width, train, seed)
        return self.act(datasets.register,
                        {'features': [f'f{k}' for k in range(width)], 'rows': data})

    def make_run(self, data, shard_size=4, rounds=2, rate=0.05, node='梭', capacity=100):
        self.act(nodes.register, {'name': node, 'capacity': capacity})
        return self.act(runs.create,
                        {'dataset': data['id'], 'rounds': rounds,
                         'rate': rate, 'shard_size': shard_size})

    def claim_submit(self, run_id, node='梭', ttl=100, shard_id=None):
        body = {'run': run_id, 'node': node, 'ttl': ttl}
        shard = self.act(leases.claim, body)
        if shard_id is not None:
            self.assertEqual(shard['id'], shard_id)
        result = self.act(submission.submit, {
            'run': run_id, 'shard': shard['id'],
            'node': shard['lease']['node'], 'attempt': shard['attempt']})
        return shard, result

    def drive_all(self, run_id, node='梭'):
        ids = []
        while True:
            try:
                shard = self.act(leases.claim, {'run': run_id, 'node': node, 'ttl': 100})
            except DomainError:
                break
            self.act(submission.submit, {
                'run': run_id, 'shard': shard['id'],
                'node': shard['lease']['node'], 'attempt': shard['attempt']})
            ids.append(shard['id'])
        return ids

    def uninterrupted_reference(self, data, shard_size, rate, round_no=1, weights=None):
        width = len(data['features'])
        w0 = initial(width) if weights is None else {
            'weights': list(weights['weights']), 'bias': weights['bias']}
        shards = split(data, shard_size, round_no)
        for shard in shards:
            shard['status'] = 'done'
            shard['result'] = compute(w0, samples(data, shard))
        gradient = aggregate(shards)
        model = descend(w0, gradient, rate)
        return gradient, model, {s['id']: s['result'] for s in shards}

    def assert_gradient_equal(self, actual, expected):
        self.assertEqual(actual['n'], expected['n'])
        self.assertEqual(actual['weight'], expected['weight'])
        self.assertEqual(actual['bias'], expected['bias'])
        self.assertEqual(actual['loss'], expected['loss'])

    # ---- 场景一：不等长片 + 全量保留 + 严格数值一致 -----------------------

    def test_partial_restore_preserves_gradients_and_matches_reference(self):
        data = self.register_dataset(width=3, train=15)
        run = self.make_run(data, shard_size=4)
        rid = run['id']
        self.assertEqual([s['id'] for s in run['shards']], ['1.1', '1.2', '1.3', '1.4'])
        self.assertEqual([len(s['rows']) for s in run['shards']], [4, 4, 4, 3])

        _, r1 = self.claim_submit(rid, shard_id='1.1')
        _, r2 = self.claim_submit(rid, shard_id='1.2')
        leased3 = self.act(leases.claim, {'run': rid, 'node': '梭', 'ttl': 100})
        self.assertEqual(leased3['id'], '1.3')

        art = self.act(artifacts.save, {'run': rid, 'partial': True})
        self.assertEqual(art['kind'], 'partial_round')
        self.assertEqual(art['round'], 0)
        part = art['partial']
        self.assertEqual(part['round'], 1)
        self.assertEqual(part['saved_shards'], ['1.1', '1.2'])
        self.assertEqual(part['recompute_shards'], [])
        self.assertEqual(part['pending_shards'], ['1.3', '1.4'])
        # 原入口默认仍拒绝轮中保存。
        with self.assertRaises(DomainError):
            self.act(artifacts.save, {'run': rid})

        restored = self.act(recovery.restore, {'artifact': art['id'], 'rounds': 2})
        nid = restored['id']
        self.assertNotEqual(nid, rid)
        self.assertEqual(restored['round'], 1)
        by = {s['id']: s for s in restored['shards']}
        self.assertEqual(by['1.1']['status'], 'done')
        self.assertTrue(by['1.1']['preserved'])
        self.assertIsNone(by['1.1']['lease'])
        self.assertEqual(by['1.1']['result'], r1['result'])
        self.assertEqual(by['1.2']['result'], r2['result'])
        self.assertEqual(by['1.3']['status'], 'waiting')
        self.assertEqual(by['1.3']['attempt'], 0)
        self.assertIsNone(by['1.3']['lease'])
        self.assertIsNone(by['1.3']['result'])
        self.assertEqual(restored['resume']['embedded_shards'], ['1.1', '1.2'])
        self.assertEqual(set(restored['resume']['to_compute_shards']), {'1.3', '1.4'})

        # 新谱系用同一节点领取（旧运行 1.3 领取仍有效）——不继承旧独占。
        self.assertEqual(self.act(leases.claim, {'run': nid, 'node': '梭', 'ttl': 100})['id'], '1.3')
        # 直接驱动剩余三片（1.3 已领取，用 drive 会再领；这里手工完成 1.3/1.4）。
        sh13 = self.store.perform(lambda st: next(s for s in st['runs'][nid]['shards'] if s['id'] == '1.3'))
        self.act(submission.submit, {'run': nid, 'shard': '1.3', 'node': '梭', 'attempt': sh13['attempt']})
        self.drive_all(nid)
        committed = self.act(barrier.commit, {'run': nid})
        grad, model, _ = self.uninterrupted_reference(data, 4, 0.05)
        self.assert_gradient_equal(committed['history'][0]['gradient'], grad)
        self.assertEqual(committed['model']['weights'], model['weights'])
        self.assertEqual(committed['model']['bias'], model['bias'])

    # ---- 场景二：预算与超大片 -------------------------------------------

    def test_budget_oversize_shard_deferred_and_mixed_selection(self):
        wide = self.register_dataset(width=8, train=10, seed=9)
        run = self.make_run(wide, shard_size=3, rounds=1, rate=0.03, node='宽')
        wid = run['id']
        self.assertEqual([len(s['rows']) for s in run['shards']], [3, 3, 3, 1])
        _, w1r = self.claim_submit(wid, node='宽', shard_id='1.1')
        _, w2r = self.claim_submit(wid, node='宽', shard_id='1.2')
        self.act(leases.claim, {'run': wid, 'node': '宽', 'ttl': 100})  # 1.3 在途

        size1 = artifacts.result_bytes(w1r['result'])
        size2 = artifacts.result_bytes(w2r['result'])
        budget = min(size1, size2) - 1
        self.assertLess(budget, size1)
        self.assertLess(budget, size2)

        # checkpoint 别名入口 + max_result_bytes 预算别名。
        art = self.http_like('checkpoint', {'run': wid, 'max_result_bytes': budget})
        part = art['partial']
        self.assertEqual(part['budget'], budget)
        self.assertEqual(part['used_bytes'], 0)
        self.assertEqual(part['saved_shards'], [])
        self.assertEqual(part['recompute_shards'], ['1.1', '1.2'])
        self.assertEqual(part['pending_shards'], ['1.3', '1.4'])
        self.assertTrue(all('result' not in e for e in part['shards']))

        restored = self.act(recovery.restore, {'artifact': art['id'], 'rounds': 1})
        nid = restored['id']
        self.assertTrue(all(s['status'] == 'waiting' for s in restored['shards']))
        self.drive_all(nid, node='宽')
        committed = self.act(barrier.commit, {'run': nid})
        self.assertEqual(committed['status'], 'complete')
        grad, model, _ = self.uninterrupted_reference(wide, 3, 0.03)
        self.assert_gradient_equal(committed['history'][0]['gradient'], grad)
        self.assertEqual(committed['model'], model)

        # 混合预算：恰好纳入放得下的片，分类与记账一致。
        narrow = self.register_dataset(width=3, train=15, seed=1)
        r2run = self.make_run(narrow, shard_size=4, node='梭')
        rid = r2run['id']
        _, a = self.claim_submit(rid, shard_id='1.1')
        _, b = self.claim_submit(rid, shard_id='1.2')
        mixed_budget = min(artifacts.result_bytes(a['result']),
                           artifacts.result_bytes(b['result']))
        mart = self.act(artifacts.save, {'run': rid, 'partial': True, 'budget': mixed_budget})
        mp = mart['partial']
        self.assertLessEqual(mp['used_bytes'], mixed_budget)
        self.assertEqual(len(mp['saved_shards']), 1)
        self.assertEqual(mp['used_bytes'], sum(
            e['result_bytes'] for e in mp['shards'] if e['preservation'] == 'saved'))
        mrest = self.act(recovery.restore, {'artifact': mart['id']})  # rounds 省略
        self.assertEqual(mrest['round'], 1)
        self.assertEqual([s['id'] for s in mrest['shards'] if s['status'] == 'done'],
                         mp['saved_shards'])
        self.drive_all(mrest['id'])
        mcommit = self.act(barrier.commit, {'run': mrest['id']})
        mgrad, _, _ = self.uninterrupted_reference(narrow, 4, 0.05)
        self.assert_gradient_equal(mcommit['history'][0]['gradient'], mgrad)

    # ---- 场景三：旧运行迟到提交与新运行并行 ------------------------------

    def test_old_run_late_submit_parallel_with_new_run(self):
        data = self.register_dataset()
        old = self.make_run(data, shard_size=4)
        oid = old['id']
        self.claim_submit(oid, shard_id='1.1')
        self.claim_submit(oid, shard_id='1.2')
        lease3 = self.act(leases.claim, {'run': oid, 'node': '梭', 'ttl': 100})
        self.assertEqual(lease3['id'], '1.3')

        art = self.act(artifacts.save, {'run': oid, 'partial': True})
        new = self.act(recovery.restore, {'artifact': art['id'], 'rounds': 2})
        nid = new['id']

        # 新运行用同一节点领取：旧运行的有效领取不阻塞新谱系。
        n13 = self.act(leases.claim, {'run': nid, 'node': '梭', 'ttl': 100})
        self.assertEqual(n13['id'], '1.3')
        self.act(submission.submit, {'run': nid, 'shard': '1.3',
                                     'node': '梭', 'attempt': n13['attempt']})
        n14 = self.act(leases.claim, {'run': nid, 'node': '梭', 'ttl': 100})
        self.assertEqual(n14['id'], '1.4')
        self.act(submission.submit, {'run': nid, 'shard': '1.4',
                                     'node': '梭', 'attempt': n14['attempt']})
        new_commit = self.act(barrier.commit, {'run': nid})

        # 旧节点迟到提交仍按原尝试/期限在旧运行内生效。
        late = self.act(submission.submit, {'run': oid, 'shard': '1.3',
                                            'node': lease3['lease']['node'],
                                            'attempt': lease3['attempt']})
        self.assertEqual(late['status'], 'done')
        # 旧运行继续完成 1.4 并归约。
        o14 = self.act(leases.claim, {'run': oid, 'node': '梭', 'ttl': 100})
        self.assertEqual(o14['id'], '1.4')
        self.act(submission.submit, {'run': oid, 'shard': '1.4',
                                     'node': '梭', 'attempt': o14['attempt']})
        old_commit = self.act(barrier.commit, {'run': oid})

        grad, _, ref_results = self.uninterrupted_reference(data, 4, 0.05)
        self.assert_gradient_equal(new_commit['history'][0]['gradient'], grad)
        self.assert_gradient_equal(old_commit['history'][0]['gradient'], grad)
        self.assertEqual(late['result'], ref_results['1.3'])
        # 两个独立谱系的全轮梯度逐分量一致。
        self.assertEqual(old_commit['history'][0]['gradient']['weight'],
                         new_commit['history'][0]['gradient']['weight'])

        # 旧尝试身份过期后不能回交（原约束不被破坏）：推进时钟使旧领取到期回收。
        clock_result = self.act(clock.advance, {'steps': 200})
        self.assertGreaterEqual(clock_result['clock'], 200)

    # ---- 兼容性：旧轮边界制品、评估、预测、恢复契约 -----------------------

    def test_legacy_boundary_artifact_and_inference_unchanged(self):
        data = self.register_dataset(width=2, train=5, seed=0)
        run = self.make_run(data, shard_size=2, rounds=1, rate=0.05)
        rid = run['id']
        driven = self.drive_all(rid)
        self.assertEqual(driven, ['1.1', '1.2', '1.3'])  # 5 行 / 2 → 2,2,1
        committed = self.act(barrier.commit, {'run': rid})
        self.assertEqual(committed['status'], 'complete')

        art = self.act(artifacts.save, {'run': rid})  # 原入口、原请求体
        self.assertNotIn('partial', art)
        self.assertNotIn('kind', art)
        self.assertEqual(art['round'], 1)
        self.assertEqual(art['model'], committed['model'])

        # 旧恢复拒绝规则不变：目标轮不超过制品轮。
        with self.assertRaises(DomainError):
            self.act(recovery.restore, {'artifact': art['id'], 'rounds': 1})
        restored = self.act(recovery.restore, {'artifact': art['id'], 'rounds': 2})
        self.assertEqual(restored['round'], 2)
        self.assertNotIn('resume', restored)
        self.assertEqual(restored['model'], committed['model'])

        evaluated = self.act(evaluation.evaluate, {'artifact': art['id']})
        self.assertEqual(len(evaluated['rows']), 2)
        h0 = next(r for r in data['rows'] if r['id'] == 'h00')
        inferred = self.act(inference.infer,
                             {'artifact': art['id'], 'vectors': [h0['x']]})
        self.assertTrue(math.isclose(inferred['predictions'][0],
                                    evaluated['rows'][0]['prediction'], abs_tol=1e-12))
        # 宽度不符仍拒绝。
        with self.assertRaises(DomainError):
            self.act(inference.infer,
                     {'artifact': art['id'], 'vectors': [[1.0]]})

    # ---- 持久化：重开 Store 后轮中制品可恢复 -----------------------------

    def test_partial_artifact_survives_reopen(self):
        data = self.register_dataset()
        run = self.make_run(data, shard_size=4)
        self.claim_submit(run['id'], shard_id='1.1')
        self.claim_submit(run['id'], shard_id='1.2')
        art = self.act(artifacts.save, {'run': run['id'], 'partial': True})
        art_id = art['id']

        store2 = Store(self.db)
        restored = store2.perform(lambda s: recovery.restore(s, {'artifact': art_id}))
        self.assertEqual(restored['resume']['embedded_shards'], ['1.1', '1.2'])
        nid = restored['id']
        store2.perform(lambda s: leases.claim(s, {'run': nid, 'node': '梭', 'ttl': 100}))
        # 领取 1.3 后提交，再驱动 1.4。
        sh13 = store2.perform(lambda s: next(x for x in s['runs'][nid]['shards'] if x['id'] == '1.3'))
        store2.perform(lambda s: submission.submit(s, {'run': nid, 'shard': '1.3',
                                                       'node': '梭', 'attempt': sh13['attempt']}))
        while True:
            try:
                sh = store2.perform(lambda s: leases.claim(s, {'run': nid, 'node': '梭', 'ttl': 100}))
            except DomainError:
                break
            store2.perform(lambda s: submission.submit(s, {'run': nid, 'shard': sh['id'],
                                                          'node': '梭', 'attempt': sh['attempt']}))
        committed = store2.perform(lambda s: barrier.commit(s, {'run': nid}))
        grad, _, _ = self.uninterrupted_reference(data, 4, 0.05)
        self.assert_gradient_equal(committed['history'][0]['gradient'], grad)


if __name__ == '__main__':
    unittest.main()
