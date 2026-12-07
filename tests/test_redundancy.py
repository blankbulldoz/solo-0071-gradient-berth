"""冗余执行模式的边界与回归测试。

运行：python3 -m tests.test_redundancy
"""
import tempfile
from pathlib import Path
from tests.harness import Harness, make_dataset, make_nodes, submit_lease
from berth.storage import Store
from berth.routes import execute_action
from berth.summary import summarize
from berth.errors import DomainError


def setup(h, train=5, nodes=(('青', 3), ('岚', 3)), **plan):
    data = make_dataset(h, train_rows=train)
    make_nodes(h, list(nodes))
    return h.call('run', dataset=data['id'], rounds=2, rate=0.05, shard_size=2, **plan)


def test_non_redundant_plan_is_identical_to_baseline():
    h = Harness()
    run = setup(h)
    key = run['id']
    assert 'redundant' not in h.run(key)['plan']
    assert 'spare_budget' not in h.run(key)
    assert all(s['backups'] == [] for s in h.run(key)['shards'])
    a = h.call('claim', run=key, node='青', ttl=4)
    h.call('claim', run=key, node='岚', ttl=4)
    h.call('advance', steps=1)
    # 即便等待，非冗余计划也永远不发副本，只报无待发分片。
    assert h.reject('claim', run=key, node='岚', ttl=3) == '节点已有在途分片'
    submit_lease(h, key, a['id'], a['lease'])
    assert not h.events('replicated', key) and not h.events('adjudicated', key)


def test_redundant_flag_is_optional_and_validated():
    h = Harness()
    make_dataset(h)
    make_nodes(h, [('青', 3)])
    data_id = h.state['datasets'] and next(iter(h.state['datasets']))
    try:
        h.call('run', dataset=data_id, rounds=1, rate=0.05, shard_size=2, redundant='yes')
        raise AssertionError('非布尔冗余开关应被拒绝')
    except DomainError as exc:
        assert '布尔' in str(exc)
    for bad in ({'wait_threshold': 0}, {'spare_budget': -1}, {'wait_threshold': 1001}):
        try:
            h.call('run', dataset=data_id, rounds=1, rate=0.05, shard_size=2,
                   redundant=True, **bad)
            raise AssertionError(f'非法冗余参数 {bad} 应被拒绝')
        except DomainError:
            pass


def test_zero_budget_keeps_baseline_lease_path():
    h = Harness()
    data = make_dataset(h, train_rows=4)
    make_nodes(h, [('青', 3), ('岚', 3)])
    run = h.call('run', dataset=data['id'], rounds=1, rate=0.05, shard_size=2,
                 redundant=True, wait_threshold=1, spare_budget=0)
    key = run['id']
    a = h.call('claim', run=key, node='青', ttl=6)   # 1.1
    b = h.call('claim', run=key, node='岚', ttl=6)   # 1.2，两片全部在途
    h.call('advance', steps=2)
    submit_lease(h, key, b['id'], b['lease'])        # 岚空闲，1.1 已过阈值
    # 慢片 1.1 已过阈值但预算为 0：被预算阻挡，不能开副本。
    assert h.reject('claim', run=key, node='岚', ttl=3) == '冗余样本预算不足，等待原租期处理'
    assert h.run(key)['spare_spent'] == 0
    submit_lease(h, key, a['id'], a['lease'])
    assert not h.events('replicated', key)


def test_capacity_blocks_replica_dispatch():
    h = Harness()
    run = setup(h, nodes=(('青', 3), ('岚', 1)), redundant=True,
                wait_threshold=1, spare_budget=10)
    key = run['id']
    a = h.call('claim', run=key, node='青', ttl=6)   # 1.1（2 行）
    small = h.call('claim', run=key, node='岚', ttl=6)
    assert small['id'] == '1.3' and len(small['rows']) == 1
    h.call('advance', steps=1)
    submit_lease(h, key, small['id'], small['lease'])
    # 岚空闲，但达阈值的慢片 1.1 是 2 行，超过容量 1 → 无候选。
    assert h.reject('claim', run=key, node='岚', ttl=3) == '没有适合该节点的待发分片'
    assert not h.events('replicated', key)
    submit_lease(h, key, a['id'], a['lease'])


def test_priority_prefers_longer_shard_on_equal_wait():
    h = Harness()
    # 4 行 / size3 → 3 行片 + 1 行片，构造不同长度；再补一个 3 行片需要更多行。
    data = make_dataset(h, train_rows=7)
    make_nodes(h, [('甲', 3), ('乙', 3), ('丙', 3)])
    run = h.call('run', dataset=data['id'], rounds=1, rate=0.05, shard_size=3,
                 redundant=True, wait_threshold=1, spare_budget=10)
    key = run['id']
    assert [len(s['rows']) for s in run['shards']] == [3, 3, 1]
    h.call('claim', run=key, node='甲', ttl=8)   # 1.1 3 行
    h.call('claim', run=key, node='乙', ttl=8)   # 1.2 3 行
    h.call('claim', run=key, node='丙', ttl=8)   # 1.3 1 行
    h.call('advance', steps=1)
    submit_lease(h, key, '1.3', h.shard(key, '1.3')['lease'])  # 丙空闲
    first = h.call('claim', run=key, node='丙', ttl=5)
    # 三片同时达阈值且同长 3 行的 1.1/1.2 → 分片号小者优先。
    assert first['id'] == '1.1'
    # 再释放一个节点验证 1.1 已有副本后跳过，选 1.2 而非小片。
    submit_lease(h, key, '1.1', h.shard(key, '1.1')['backups'][0])
    second = h.call('claim', run=key, node='丙', ttl=5)
    assert second['id'] == '1.2'


def test_only_one_active_backup_per_shard():
    h = Harness()
    data = make_dataset(h, train_rows=7)
    make_nodes(h, [('甲', 3), ('乙', 3), ('丙', 3)])
    # 7 行 / size2 → 四片（2,2,2,1）。先让四片全部进入在途，再制造空闲节点。
    run = h.call('run', dataset=data['id'], rounds=1, rate=0.05, shard_size=2,
                 redundant=True, wait_threshold=1, spare_budget=10)
    key = run['id']
    h.call('claim', run=key, node='甲', ttl=8)   # 1.1
    h.call('claim', run=key, node='乙', ttl=8)   # 1.2
    h.call('claim', run=key, node='丙', ttl=8)   # 1.3
    # 丙提交 1.3 并领取最后的待发片 1.4，使四片全部在途。
    submit_lease(h, key, '1.3', h.shard(key, '1.3')['lease'])
    h.call('claim', run=key, node='丙', ttl=8)   # 1.4
    assert not any(s['status'] == 'waiting' for s in h.run(key)['shards'])
    h.call('advance', steps=1)
    # 丙再提交 1.4 后空闲，为最早慢片 1.1 开副本。
    submit_lease(h, key, '1.4', h.shard(key, '1.4')['lease'])
    h.call('claim', run=key, node='丙', ttl=5)
    s11 = h.shard(key, '1.1')
    assert len(s11['backups']) == 1 and s11['backups'][0]['node'] == '丙'
    # 丙提交 1.1 的副本赢得裁决后重新空闲；1.1 已完成、1.2 尚无副本，转而选 1.2。
    submit_lease(h, key, '1.1', s11['backups'][0])
    assert h.shard(key, '1.1')['status'] == 'done'
    h.call('claim', run=key, node='丙', ttl=5)
    assert h.shard(key, '1.2')['backups'][0]['node'] == '丙'


def test_backup_expiry_releases_node_but_keeps_primary():
    h = Harness()
    # 3 训练行 / size2 → 两片（2 行 + 1 行），两节点可一次性领完，无待发片干扰。
    data = make_dataset(h, train_rows=3)
    make_nodes(h, [('青', 3), ('岚', 3)])
    run = h.call('run', dataset=data['id'], rounds=1, rate=0.05, shard_size=2,
                 redundant=True, wait_threshold=1, spare_budget=10)
    key = run['id']
    a = h.call('claim', run=key, node='青', ttl=10)   # 1.1
    b = h.call('claim', run=key, node='岚', ttl=10)   # 1.2
    h.call('advance', steps=2)
    submit_lease(h, key, b['id'], b['lease'])         # 岚空闲，此时仅 1.1 达阈值
    backup = h.call('claim', run=key, node='岚', ttl=2)   # 副本截止 4
    assert backup['id'] == '1.1'
    h.call('advance', steps=2)                            # t=4，副本到期、主领取仍有效
    s11 = h.shard(key, '1.1')
    assert s11['status'] == 'leased' and s11['backups'] == []
    assert s11['lease']['node'] == '青'
    assert any(e['kind'] == 'expired' and e['node'] == '岚' for e in h.state['events'])
    # 岚已空闲；主领取青仍可正常提交并成为该片唯一结果。
    submit_lease(h, key, '1.1', s11['lease'])
    assert s11['status'] == 'done'


def test_persistence_round_trip_keeps_backups_and_budget():
    with tempfile.TemporaryDirectory() as folder:
        store = Store(str(Path(folder) / 'state.sqlite3'))
        def do(action, **body):
            return execute_action(store, action, body)
        data = do('dataset', features=['响应', '变化'],
                  rows=[{'id': f'g{i}', 'split': 'train', 'x': [1, 1], 'y': 1} for i in range(4)]
                       + [{'id': 'h0', 'split': 'holdout', 'x': [1, 1], 'y': 1}])
        do('node', name='青', capacity=3)
        do('node', name='岚', capacity=3)
        run = do('run', dataset=data['id'], rounds=2, rate=0.05, shard_size=2,
                 redundant=True, wait_threshold=1, spare_budget=4)
        key = run['id']
        do('claim', run=key, node='青', ttl=8)   # 1.1
        do('claim', run=key, node='岚', ttl=8)   # 1.2，两片全部在途
        do('advance', steps=1)
        do('submit', run=key, shard='1.2', node='岚', attempt=1)
        do('claim', run=key, node='岚', ttl=5)   # 无待发片 → 1.1 副本（2 行，预算 4→2）
        # 重新打开存储，状态应完整恢复。
        store2 = Store(str(Path(folder) / 'state.sqlite3'))
        overview = store2.perform(summarize, write=False)
        restored = next(r for r in overview['runs'] if r['id'] == key)
        s11 = next(s for s in restored['shards'] if s['id'] == '1.1')
        assert restored['spare_budget'] == 4 and restored['spare_spent'] == 2
        assert len(s11['backups']) == 1 and s11['backups'][0]['node'] == '岚'


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for test in tests:
        test()
        print(f'通过 {test.__name__}')
    print(f'\n共 {len(tests)} 项冗余边界与回归测试全部通过。')


if __name__ == '__main__':
    main()
