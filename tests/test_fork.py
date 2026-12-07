"""分叉对照能力与设备级配对统计的回归测试（标准库 unittest）。

运行：``python3 -m unittest discover -s tests -v`` 或 ``python3 tests/test_fork.py``
"""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from berth.storage import Store
from berth.routes import execute_action, overview
from berth.errors import DomainError
from berth import paired


def drive_rounds(act, run_id, rounds, node='n1'):
    for _ in range(rounds):
        while True:
            try:
                shard = act('claim', run=run_id, node=node, ttl=1000)
            except DomainError as exc:
                if '没有适合该节点的待发分片' in str(exc):
                    break
                raise
            act('submit', run=run_id, shard=shard['id'], node=node, attempt=shard['attempt'])
        act('commit', run=run_id)


def linear_rows(n_train=24, n_devices=4, rows_per_device=8, seed=7):
    import random
    rng = random.Random(seed)
    rows = []
    for i in range(n_train):
        x = [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)]
        y = 1.1 * x[0] - 0.7 * x[1] + 0.4 + rng.gauss(0, 0.05)
        rows.append({'id': f'train-{i}', 'split': 'train', 'x': x, 'y': y})
    for d in range(n_devices):
        for r in range(rows_per_device):
            x = [0.6 * d - 1.0 + rng.gauss(0, 0.1), rng.uniform(-1, 1)]
            y = 1.1 * x[0] - 0.7 * x[1] + 0.4 + rng.gauss(0, 0.05)
            rows.append({'id': f'h{d}-{r}', 'split': 'holdout', 'device': f'dev-{d:02d}',
                         'material': 'panel-a', 'x': x, 'y': y})
    for d in range(n_devices):
        for r in range(rows_per_device):
            x = [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)]
            y = 1.1 * x[0] - 0.7 * x[1] + 0.4 + rng.gauss(0, 0.05)
            rows.append({'id': f'g{d}-{r}', 'split': 'holdout', 'device': f'gdev-{d:02d}',
                         'material': 'panel-b', 'x': x, 'y': y})
    return rows


class StatisticsTests(unittest.TestCase):
    def test_t_critical_matches_table(self):
        self.assertAlmostEqual(paired.t_critical(15), 2.131449546, places=9)
        self.assertAlmostEqual(paired.t_critical(1), 12.706204736, places=6)
        self.assertAlmostEqual(paired.t_critical(10 ** 9), 1.959963985, places=6)

    def test_t_interval_known_vector(self):
        d = [0.10, 0.12, 0.08, 0.15, 0.09, 0.11, 0.13, 0.07, 0.14, 0.10,
             0.12, 0.09, 0.11, 0.13, 0.08, 0.10]
        ti = paired.t_interval(d)
        self.assertAlmostEqual(ti['mean'], 0.1075, places=9)
        self.assertAlmostEqual(ti['low'], 0.09527, places=4)
        self.assertAlmostEqual(ti['high'], 0.11973, places=4)
        self.assertLess(ti['p_two_sided'], 1e-10)

    def test_sign_test_all_positive(self):
        st = paired.sign_test_p([0.1] * 16)
        self.assertEqual(st['positive'], 16)
        self.assertAlmostEqual(st['p_two_sided'], 2 / 2 ** 16, places=12)

    def test_bootstrap_deterministic(self):
        d = [0.1, -0.2, 0.3, 0.05, -0.05, 0.2, 0.15, -0.1]
        a = paired.bootstrap_interval(d, draws=1000, seed=42)
        b = paired.bootstrap_interval(d, draws=1000, seed=42)
        self.assertEqual((a['low'], a['high']), (b['low'], b['high']))
        self.assertLess(a['low'], a['mean'])
        self.assertGreater(a['high'], a['mean'])

    def test_concentration_threshold(self):
        units = [{'device': f'd{i}', 'delta': v} for i, v in enumerate(
            [3.0, 2.0, 1.0, 0.01, -0.001] + [0.002] * 11)]
        c = paired.concentration(units)
        self.assertEqual(c['meaningful_positive_devices'], 3)
        self.assertGreaterEqual(c['top3_share_of_positive_gain'], 0.99)

    def test_pair_evaluations_detects_missing_rows(self):
        left = {'rows': [{'id': 'a', 'device': 'd1', 'square': 1.0, 'prediction': 0, 'target': 0}]}
        right = {'rows': [{'id': 'b', 'device': 'd1', 'square': 2.0, 'prediction': 0, 'target': 0}]}
        pairs, readiness = paired.pair_evaluations(left, right)
        self.assertFalse(readiness['paired'])
        self.assertTrue(any('行身份集合' in r for r in readiness['reasons']))


class ForkFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / 'test.sqlite3'
        self.store = Store(str(self.db))

    def tearDown(self):
        self.tmp.cleanup()

    def act(self, action, **body):
        return execute_action(self.store, action, body)

    def _build_world(self):
        ds = self.act('dataset', features=['x1', 'x2'], rows=linear_rows())
        self.act('node', name='n1', capacity=1000)
        run = self.act('run', dataset=ds['id'], rounds=2, rate=0.06, shard_size=4)
        drive_rounds(self.act, run['id'], 2)
        art = self.act('artifact', run=run['id'])
        return ds, art

    def test_device_material_contract_and_legacy_rows(self):
        ds, art = self._build_world()
        ev_a = self.act('evaluate', artifact=art['id'], material='panel-a')
        ev_b = self.act('evaluate', artifact=art['id'], material='panel-b')
        ev_all = self.act('evaluate', artifact=art['id'])
        self.assertEqual(len(ev_a['rows']), 32)
        self.assertEqual(len(ev_b['rows']), 32)
        self.assertEqual(len(ev_all['rows']), 64)
        self.assertTrue(all(r['device'] and r['material'] == 'panel-a' for r in ev_a['rows']))
        # 旧契约行（无 device/material）仍可登记与评估
        legacy = [{'id': 'l1', 'split': 'train', 'x': [0.0], 'y': 1.0},
                  {'id': 'l2', 'split': 'train', 'x': [1.0], 'y': 2.0},
                  {'id': 'lh1', 'split': 'holdout', 'x': [0.5], 'y': 1.5}]
        ds2 = self.act('dataset', features=['f'], rows=legacy)
        run2 = self.act('run', dataset=ds2['id'], rounds=1, rate=0.1, shard_size=1)
        drive_rounds(self.act, run2['id'], 1)
        art2 = self.act('artifact', run=run2['id'])
        ev_legacy = self.act('evaluate', artifact=art2['id'])
        self.assertEqual(len(ev_legacy['rows']), 1)
        self.assertIsNone(ev_legacy['rows'][0]['device'])

    def test_fork_creates_independent_runs_and_matched_checkpoint(self):
        ds, art = self._build_world()
        fork = self.act('fork', artifact=art['id'], name='单元分叉', branches=[
            {'key': 'A', 'label': '慢', 'rate': 0.03, 'shard_size': 4, 'added_rounds': 2},
            {'key': 'B', 'label': '快', 'rate': 0.15, 'shard_size': 9, 'added_rounds': 3}])
        self.assertEqual(fork['base_artifact'], art['id'])
        self.assertEqual(len(fork['branches']), 2)
        run_ids = [b['run'] for b in fork['branches']]
        self.assertNotEqual(run_ids[0], run_ids[1])
        plans = {b['key']: b['plan'] for b in fork['branches']}
        self.assertNotEqual(plans['A']['id'], plans['B']['id'])
        self.assertEqual(plans['A']['rate'], 0.03)
        self.assertEqual(plans['B']['shard_size'], 9)
        # 两支是普通运行，可独立推进
        drive_rounds(self.act, run_ids[0], 1)
        drive_rounds(self.act, run_ids[1], 1)
        rep = self.act('fork_check', fork=fork['id'], at=1, material='panel-a',
                       bootstrap_draws=300, seed=11)
        self.assertTrue(rep['paired'])
        self.assertEqual(rep['traversal']['traversed_added_samples'], 24)
        self.assertEqual(rep['material_manifest']['n_devices'], 4)
        self.assertEqual(rep['material_manifest']['rows_per_device'], [8])
        self.assertEqual(rep['material_manifest']['n_rows'], 32)
        for key in ('A', 'B'):
            self.assertIn(key, rep['mse'])
            self.assertIn('decision', rep['gain_vs_base'][key])
        # 检查点制品已落库且可被普通 evaluate 使用
        for key in ('A', 'B'):
            ev = self.act('evaluate', artifact=rep['artifacts'][key], material='panel-a')
            self.assertEqual(len(ev['rows']), 32)
        # 未配齐：双方只到 cp1，请求 cp2
        bad = self.act('fork_check', fork=fork['id'], at=2, material='panel-a')
        self.assertFalse(bad['paired'])
        self.assertTrue(bad['reasons'])
        # 未知材料拒绝
        with self.assertRaises(DomainError):
            self.act('fork_check', fork=fork['id'], at=1, material='nope')
        # 分叉配置校验：恰好两支、不同标识、合法学习率
        with self.assertRaises(DomainError):
            self.act('fork', artifact=art['id'], branches=[
                {'key': 'A', 'rate': 0.1, 'shard_size': 2, 'added_rounds': 1}])
        with self.assertRaises(DomainError):
            self.act('fork', artifact=art['id'], branches=[
                {'key': 'A', 'rate': 1.5, 'shard_size': 2, 'added_rounds': 1},
                {'key': 'B', 'rate': 0.1, 'shard_size': 2, 'added_rounds': 1}])
        # 状态持久化：重开库仍可见合法分叉与报告（两次非法 fork 均在落库前被拒绝）
        store2 = Store(str(self.db))
        ov = overview(store2)
        self.assertEqual(len(ov['forks']), 1)
        self.assertGreaterEqual(len(ov['fork_reports']), 1)

    def test_shard_size_neutral_at_matched_traversal(self):
        ds, art = self._build_world()
        fork = self.act('fork', artifact=art['id'], branches=[
            {'key': 'C', 'rate': 0.05, 'shard_size': 2, 'added_rounds': 2},
            {'key': 'D', 'rate': 0.05, 'shard_size': 12, 'added_rounds': 2}])
        for b in fork['branches']:
            drive_rounds(self.act, b['run'], 2)
        rep = self.act('fork_check', fork=fork['id'], at=2, material='panel-a',
                       bootstrap_draws=300, seed=5)
        self.assertTrue(rep['paired'])
        self.assertAlmostEqual(rep['branch_pair']['analysis']['mean_paired_delta'], 0.0, delta=1e-10)
        ov = overview(self.store)
        arts = {a['id']: a for a in ov['artifacts']}
        mc, md = arts[rep['artifacts']['C']]['model'], arts[rep['artifacts']['D']]['model']
        wdiff = max(abs(x - y) for x, y in zip(mc['weights'], md['weights']))
        self.assertLess(wdiff, 1e-10)
        self.assertLess(abs(mc['bias'] - md['bias']), 1e-10)
        # 实际分片数量确实不同
        runs = {r['id']: r for r in ov['runs']}
        c_run = runs[fork['branches'][0]['run']]
        d_run = runs[fork['branches'][1]['run']]
        c_shards = sum(len(h['shards']) for h in c_run['history'])
        d_shards = sum(len(h['shards']) for h in d_run['history'])
        self.assertGreater(c_shards, d_shards * 3)

    def test_ordinary_restore_keeps_plan_identity(self):
        ds, art = self._build_world()
        restored = self.act('restore', artifact=art['id'], rounds=art['round'] + 1)
        self.assertEqual(restored['parent'], art['id'])
        self.assertEqual(restored['plan']['rate'], art['plan']['rate'])
        self.assertEqual(restored['plan']['shard_size'], art['plan']['shard_size'])
        self.assertEqual(restored['model'], art['model'])
        drive_rounds(self.act, restored['id'], 1)
        new_art = self.act('artifact', run=restored['id'])
        self.assertEqual(new_art['round'], art['round'] + 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
