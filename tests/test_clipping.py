"""逐样本梯度裁剪的领域层回归测试（标准库 unittest，无外部依赖）。

运行：``python3 -m unittest discover -s tests -v``
"""

import math
import tempfile
import unittest
from pathlib import Path

from berth.errors import DomainError
from berth.storage import Store
from berth.routes import execute_action

ROWS = [
    {'id': 'a1', 'split': 'train', 'x': [1.0], 'y': 1.0},
    {'id': 'a2', 'split': 'train', 'x': [2.0], 'y': 1.0},
    {'id': 'a3', 'split': 'train', 'x': [1.0], 'y': 2.0},
    {'id': 'a4', 'split': 'train', 'x': [3.0], 'y': 1.0},
    {'id': 'big', 'split': 'train', 'x': [2.0], 'y': -100.0},
    {'id': 'h1', 'split': 'holdout', 'x': [1.0], 'y': 1.5},
]
CAP = 10.0
RATE = 0.1


def ref_round(rows, w=0.0, b=0.0, cap=None, rate=None):
    sw = sb = 0.0
    out = []
    for row in rows:
        e = b + w * row['x'][0] - row['y']
        gw, gb = 2.0 * e * row['x'][0], 2.0 * e
        norm = math.sqrt(gw * gw + gb * gb)
        scale = 1.0
        clipped = norm > cap if cap else False
        if clipped:
            scale = cap / norm
            gw, gb = gw * scale, gb * scale
        sw += gw
        sb += gb
        out.append({'id': row['id'], 'norm_before': norm, 'scale': scale,
                    'clipped': clipped, 'gw': gw, 'gb': gb})
    n = len(rows)
    grad_w, grad_b = sw / n, sb / n
    model = None if rate is None else {'w': w - rate * grad_w, 'b': b - rate * grad_b}
    return grad_w, grad_b, out, model


class ClippingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / 'test.sqlite3')
        self.store = Store(self.db)
        self.dataset = self.act('dataset', features=['x'], rows=ROWS)
        self.act('node', name='节点甲', capacity=5)

    def tearDown(self):
        self.tmp.cleanup()

    def act(self, action, **body):
        return execute_action(self.store, action, body)

    def snapshot(self):
        return self.store.perform(lambda state: state, write=False)

    def complete_round(self, run_id, node='节点甲'):
        """领取并提交当前轮全部待发分片，然后提交屏障。"""
        while True:
            run = self.snapshot()['runs'][run_id]
            waiting = [s for s in run['shards'] if s['status'] == 'waiting']
            if not waiting:
                return self.act('commit', run=run_id)
            shard = self.act('claim', run=run_id, node=node, ttl=100)
            self.act('submit', run=run_id, node=shard['lease']['node'],
                     shard=shard['id'], attempt=shard['attempt'])

    def test_legacy_plan_without_clipping_is_unchanged(self):
        run = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE, shard_size=2)
        self.assertEqual(set(run['plan'].keys()),
                         {'id', 'dataset', 'rounds', 'rate', 'shard_size'})
        committed = self.complete_round(run['id'])
        entry = committed['history'][0]
        self.assertNotIn('clipping', entry)
        gw, gb, _, model = ref_round([r for r in ROWS if r['split'] == 'train'], rate=RATE)
        self.assertTrue(math.isclose(entry['gradient']['weight'][0], gw, rel_tol=1e-12))
        self.assertTrue(math.isclose(entry['gradient']['bias'], gb, rel_tol=1e-12))
        self.assertTrue(math.isclose(committed['model']['weights'][0], model['w'], rel_tol=1e-12))
        self.assertTrue(math.isclose(committed['model']['bias'], model['b'], rel_tol=1e-12))
        self.assertEqual(self.snapshot().get('clip_evidence', {}), {})

    def test_shard_lengths_2_and_5_give_identical_clipped_update(self):
        s2 = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                      shard_size=2, clip_norm=CAP, evidence_limit=2)
        s5 = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                      shard_size=5, clip_norm=CAP, evidence_limit=2)
        c2 = self.complete_round(s2['id'])
        c5 = self.complete_round(s5['id'])
        e2 = c2['history'][0]['clipping']
        e5 = c5['history'][0]['clipping']
        self.assertEqual(c2['history'][0]['gradient']['weight'],
                         c5['history'][0]['gradient']['weight'])
        self.assertEqual(c2['history'][0]['gradient']['bias'],
                         c5['history'][0]['gradient']['bias'])
        self.assertEqual(c2['model'], c5['model'])
        gw, gb, rows, model = ref_round([r for r in ROWS if r['split'] == 'train'],
                                        cap=CAP, rate=RATE)
        self.assertTrue(math.isclose(c2['model']['weights'][0], model['w'], rel_tol=1e-10))
        self.assertTrue(math.isclose(c2['model']['bias'], model['b'], rel_tol=1e-10))
        self.assertEqual(e2['clipped_count'], 1)
        self.assertEqual(e2['total'], 5)
        self.assertEqual([r['id'] for r in e2['rows']], ['big', 'a4'])
        self.assertEqual(e2['rows'][0]['shard'], '1.3')
        self.assertEqual(e5['rows'][0]['shard'], '1.1')
        self.assertTrue(e2['truncated'])
        big = next(r for r in rows if r['id'] == 'big')
        self.assertTrue(math.isclose(e2['rows'][0]['norm_before'], big['norm_before'], rel_tol=1e-12))
        self.assertTrue(math.isclose(e2['rows'][0]['norm_after'], CAP, rel_tol=1e-9))
        # 旧的无裁剪更新被 big 主导到负权，裁剪后回到多数样本方向。
        plain = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE, shard_size=2)
        cp = self.complete_round(plain['id'])
        self.assertAlmostEqual(cp['model']['weights'][0], -7.68, places=10)
        self.assertGreater(c2['model']['weights'][0], 0)

    def test_budget_does_not_block_recompute_for_any_sample(self):
        run = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                       shard_size=2, clip_norm=CAP, evidence_limit=1)
        committed = self.complete_round(run['id'])
        ev = committed['history'][0]['clipping']
        self.assertEqual([r['id'] for r in ev['rows']], ['big'])
        self.assertEqual(ev['evidence_saved'], 1)
        # 预算外的小范数样本仍可复算，且结果是未裁剪。
        again = self.act('clip_recompute', run=run['id'], round=1, sample='a1')
        self.assertFalse(again['clipped'])
        self.assertTrue(math.isclose(again['norm_before'], math.sqrt(8.0), rel_tol=1e-12))
        self.assertEqual(again['vector_before'], [-2.0, -2.0])
        # 预算内的主导样本复算与证据/更新一致。
        big = self.act('recompute_clip', run=run['id'], sample_id='big')
        self.assertTrue(big['clipped'])
        self.assertTrue(math.isclose(big['norm_after'], CAP, rel_tol=1e-9))
        self.assertTrue(math.isclose(big['vector_after'][0], 4 * math.sqrt(5), rel_tol=1e-10))
        with self.assertRaises(DomainError):
            self.act('clip_recompute', run=run['id'], round=1, sample='ghost')

    def test_nested_and_alias_policy_parsing(self):
        run = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                       shard_size=5, clip={'max_norm': CAP, 'evidence_rows': 3})
        self.assertEqual(run['plan']['clip_norm'], CAP)
        self.assertEqual(run['plan']['evidence_limit'], 3)
        committed = self.complete_round(run['id'])
        ev = committed['history'][0]['clipping']
        self.assertEqual(ev['evidence_budget'], 3)
        self.assertEqual(len(ev['rows']), 3)  # top3: big, a4, a3

    def test_invalid_policy_rejected(self):
        # clip_norm 缺省或为 0 表示不裁剪（旧计划语义），不报错。
        disabled = self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                            shard_size=2, clip_norm=0)
        self.assertNotIn('clip_norm', disabled['plan'])
        with self.assertRaises(DomainError):
            self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                     shard_size=2, clip_norm=-1)
        with self.assertRaises(DomainError):
            self.act('run', dataset=self.dataset['id'], rounds=1, rate=RATE,
                     shard_size=2, clip_norm=CAP, evidence_limit=0)

    def test_pause_resume_artifact_restore_continues_with_policy(self):
        run = self.act('run', dataset=self.dataset['id'], rounds=3, rate=RATE,
                       shard_size=2, clip_norm=CAP, evidence_limit=1)
        first = self.act('claim', run=run['id'], node='节点甲', ttl=100)
        self.assertEqual(first['id'], '1.1')
        self.act('pause', run=run['id'])
        with self.assertRaises(DomainError):
            self.act('advance', steps=1)
        with self.assertRaises(DomainError):
            self.act('claim', run=run['id'], node='节点甲', ttl=10)
        with self.assertRaises(DomainError):
            self.act('submit', run=run['id'], node=first['lease']['node'],
                     shard=first['id'], attempt=first['attempt'])
        self.act('resume', run=run['id'])
        self.act('submit', run=run['id'], node=first['lease']['node'],
                 shard=first['id'], attempt=first['attempt'])
        c1 = self.complete_round(run['id'])
        self.assertEqual(c1['completed'], 1)
        self.assertEqual(c1['history'][0]['clipping']['rows'][0]['id'], 'big')
        artifact = self.act('artifact', run=run['id'])
        self.assertEqual(artifact['plan']['clip_norm'], CAP)
        restored = self.act('restore', artifact=artifact['id'], rounds=3)
        self.assertEqual(restored['round'], 2)
        self.assertEqual(restored['plan']['clip_norm'], CAP)
        self.assertEqual(restored['plan']['evidence_limit'], 1)
        self.assertEqual(restored['model'], artifact['model'])
        c2 = self.complete_round(restored['id'])
        self.assertEqual(c2['history'][0]['round'], 2)
        c3 = self.complete_round(restored['id'])
        self.assertEqual(c3['status'], 'complete')
        self.assertEqual(c3['completed'], 3)
        clips = self.snapshot()['clip_evidence']
        self.assertEqual(set(clips), {f"{run['id']}#1", f"{restored['id']}#2",
                                      f"{restored['id']}#3"})
        # 重开同一数据库文件，证据仍在。
        reopened = Store(self.db)
        state = reopened.perform(lambda s: s, write=False)
        self.assertIn(f"{restored['id']}#3", state['clip_evidence'])


if __name__ == '__main__':
    unittest.main()
