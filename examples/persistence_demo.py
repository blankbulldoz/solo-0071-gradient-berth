"""持久化层重构前后的读写范围对比与一致性演示（仅标准库）。

运行（在 /workspace 下）::

    python3 -m examples.persistence_demo

它会：

1. 用重构前的整份 blob 实现（``berth.legacy_blob.BlobStore``）种出一个含
   大量已完成轮次、历史梯度与事件的旧 SQLite 文件；
2. 把同一份旧库交给重构后的 ``berth.storage.Store`` 首次打开，验证一次性
   迁移后 ``overview`` 与旧实现逐值相等、旧 ``berth`` 表保留；
3. 在两份相同种子副本上执行同一条短操作流（建运行、领取、过期回收、提交、
   轮次归约、概况），用 Scope 计量对比每次短操作实际读取/写入的字节、行数
   与 SQL 语句数，并给出库文件与 dbstat 分页分布；
4. 经真实 HTTP 服务演示两个运行同时争用同一节点（20 线程突发 + 12 轮
   双跑竞争），校验全局“一个节点只有一个有效领取”；
5. 演示一个线程在运行 W 上连续提交轮次、另一些线程同时反复读取概况和另一个
   运行 R 的作用域快照（WAL 并发，行范围互不重叠）；
6. 校验进程重启、失败回滚、SIGKILL 崩溃恢复后无重复事件、无制品丢失，
   以及仅含原始 ``berth`` 表的最小旧库可直接打开。

任何不变量失败都会以非零退出码结束。
"""

import json
import os
import http.client
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from berth.legacy_blob import BlobStore
from berth.storage import Store, canonical
from berth.routes import ACTIONS
from berth.summary import summarize
from berth.server import server

ROUNDS = int(os.environ.get('BERTH_DEMO_ROUNDS', '48'))
WIDTH = int(os.environ.get('BERTH_DEMO_WIDTH', '12'))
TRAIN = int(os.environ.get('BERTH_DEMO_TRAIN', '48'))
HOLDOUT = int(os.environ.get('BERTH_DEMO_HOLDOUT', '6'))
SHARD = int(os.environ.get('BERTH_DEMO_SHARD', '6'))
SHARDS_PER_ROUND = TRAIN // SHARD

WORK = Path(tempfile.mkdtemp(prefix='berth-persistence-demo-'))


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------

def section(title):
    print('\n' + '=' * 92)
    print(title)
    print('=' * 92)


def info(key, value):
    print(f'  · {key}: {value}')


def kb(n):
    return f'{n / 1024:8.1f} KiB'


def call_action(store, action, body, write=None, meter=None, tag=''):
    use_write = (action != 'infer') if write is None else write
    return store.perform(lambda state: ACTIONS[action](state, body),
                         write=use_write, meter=meter, label=tag)


def overview_of(store, meter=None):
    return store.perform(summarize, write=False, meter=meter, label='overview')


def http_call(base, action, body=None, retries=3):
    """发起 HTTP 调用；对连接级瞬时重置做有限重试。

    领域 4xx 响应不重试（claim 等操作在服务端事务内受全局不变量保护，
    即便重试时前一请求已提交，也只会得到“节点已有在途分片”的 400，
    不会产生第二个有效领取）。
    """
    url = base + action
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    last_exc = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return response.status, json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read().decode('utf-8'))
            except Exception:
                payload = {'error': f'HTTP {exc.code}'}
            return exc.code, payload
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
                TimeoutError, http.client.RemoteDisconnected, OSError) as exc:
            last_exc = exc
            time.sleep(0.05 * (attempt + 1))
    raise ConnectionError(f'HTTP {action} 连续 {retries} 次连接失败: {last_exc!r}')


def make_rows(train=TRAIN, holdout=HOLDOUT, width=WIDTH):
    rows = []
    total = train + holdout
    for i in range(total):
        split = 'train' if i < train else 'holdout'
        rows.append({'id': f'sample-{i:03d}', 'split': split,
                     'x': [round((i / max(1, total - 1)) * 2 - 1 + 0.03 * j, 6)
                           for j in range(width)],
                     'y': round(0.7 * (i % 7) + 0.2, 6)})
    return rows


DATA_BODY = {'features': [f'特征{j:02d}' for j in range(WIDTH)],
             'rows': make_rows()}

# HTTP 并发/持久化阶段使用独立的固定规模数据集，与阶段 1-3 的可调种子规模解耦，
# 保证 20 线程突发 + 12 轮竞争 + R/W 多轮驱动始终有足够分片。
CONTENTION_TRAIN = 40
CONTENTION_HOLDOUT = 4
CONTENTION_WIDTH = 4
CONTENTION_BODY = {
    'features': [f'c{j}' for j in range(CONTENTION_WIDTH)],
    'rows': make_rows(CONTENTION_TRAIN, CONTENTION_HOLDOUT, CONTENTION_WIDTH),
}


def drive_run_http(base, run_id, node):
    """通过 HTTP 把一个运行按当前轮分片顺序驱动到结束（领取+提交+归约）。"""
    commits = []
    while True:
        _, ov = http_call(base, 'overview')
        current = next(r for r in ov['runs'] if r['id'] == run_id)
        if current['status'] == 'complete':
            return commits, current
        for shard in [s for s in current['shards'] if s['status'] == 'waiting']:
            st, claimed = http_call(base, 'claim',
                                    {'run': run_id, 'node': node, 'ttl': 1000})
            if st != 200:
                raise RuntimeError(f'领取失败 {run_id}: {st} {claimed}')
            st, submitted = http_call(base, 'submit', {
                'run': run_id, 'shard': claimed['id'], 'node': node,
                'attempt': claimed['attempt']})
            if st != 200:
                raise RuntimeError(f'提交失败 {run_id}/{claimed["id"]}: {st} {submitted}')
        st, committed = http_call(base, 'commit', {'run': run_id})
        if st != 200:
            raise RuntimeError(f'归约失败 {run_id}: {st} {committed}')
        commits.append(committed)


def page_distribution(path):
    conn = sqlite3.connect(str(path))
    try:
        rows = conn.execute(
            'SELECT name, COALESCE(SUM(pgsize),0) FROM dbstat GROUP BY name '
            'ORDER BY 2 DESC').fetchall()
        integrity = conn.execute('PRAGMA integrity_check').fetchone()[0]
        return rows, integrity
    finally:
        conn.close()


def file_sizes(path):
    path = Path(path)
    total = path.stat().st_size if path.exists() else 0
    wal = path.with_name(path.name + '-wal')
    if wal.exists():
        total += wal.stat().st_size
    return total


# ---------------------------------------------------------------------------
# 阶段 1：用旧实现种出“很多已完成轮”的旧库
# ---------------------------------------------------------------------------

def phase_seed_legacy():
    section('阶段 1 · 用重构前的整份 blob 实现种入含大量已完成轮的旧状态')
    seed = WORK / 'seed-legacy.sqlite3'
    store = BlobStore(seed)
    data = call_action(store, 'dataset', DATA_BODY)
    dataset_id = data['id']
    call_action(store, 'node', {'name': 'old-worker', 'capacity': 1000})
    call_action(store, 'node', {'name': 'shared-node', 'capacity': 1000})
    run = call_action(store, 'run', {'dataset': dataset_id, 'rounds': ROUNDS,
                                    'rate': 0.05, 'shard_size': SHARD})
    old_run = run['id']
    t0 = time.perf_counter()
    for round_no in range(1, ROUNDS + 1):
        for _ in range(SHARDS_PER_ROUND):
            shard = call_action(store, 'claim',
                                {'run': old_run, 'node': 'old-worker', 'ttl': 1000})
            call_action(store, 'submit', {'run': old_run, 'shard': shard['id'],
                                          'node': 'old-worker',
                                          'attempt': shard['attempt']})
        committed = call_action(store, 'commit', {'run': old_run})
        assert committed['completed'] == round_no
    seed_ms = (time.perf_counter() - t0) * 1000
    legacy_overview = overview_of(store)
    raw = sqlite3.connect(str(seed))
    blob_bytes = raw.execute('SELECT length(state) FROM berth WHERE id=1').fetchone()[0]
    raw.close()
    info('种子文件', seed)
    info('规模', f'{ROUNDS} 个已完成轮 × {SHARDS_PER_ROUND} 片/轮 × {WIDTH} 特征；'
                 f'事件 {len(legacy_overview["events"])} 条；旧 blob 单行 {kb(blob_bytes)}')
    info('旧实现完成全部种子操作耗时', f'{seed_ms / 1000:.2f} s（每次操作都重写整份增长中的 blob）')
    info('种子库文件+WAL 体积', kb(file_sizes(seed)))
    return {'seed': seed, 'dataset': dataset_id, 'run': old_run,
            'legacy_overview': legacy_overview, 'blob_bytes': blob_bytes}


# ---------------------------------------------------------------------------
# 阶段 2：旧库迁移与逐值等价
# ---------------------------------------------------------------------------

def phase_migration(seed_info):
    section('阶段 2 · 既有 SQLite 文件首次由新存储打开：迁移 + 结构/数值等价')
    migrated = WORK / 'migrated.sqlite3'
    shutil.copy2(seed_info['seed'], migrated)
    new_store = Store(migrated)  # 构造时自动迁移
    new_overview = overview_of(new_store)
    legacy_text = canonical(seed_info['legacy_overview'])
    new_text = canonical(new_overview)
    assert legacy_text == new_text, '迁移后 overview 与旧实现不一致'
    info('overview 深比较（canonical JSON）', f'完全相等（{len(legacy_text)} 字符）')

    conn = sqlite3.connect(str(migrated))
    counts = {t: conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
              for t in ('meta', 'dataset', 'node', 'run', 'run_round', 'shard',
                        'artifact', 'evaluation', 'event')}
    legacy_table = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='berth'").fetchone()[0]
    legacy_blob_now = conn.execute('SELECT length(state) FROM berth WHERE id=1').fetchone()[0]
    conn.close()
    info('新表行数', json.dumps(counts, ensure_ascii=False))
    info('旧 berth 表保留', f'{legacy_table == 1}，其原始 blob 仍为 {kb(legacy_blob_now)}（迁移只读不删）')
    assert counts['run'] == 1 and counts['run_round'] == ROUNDS
    assert counts['event'] == len(seed_info['legacy_overview']['events'])
    assert legacy_table == 1 and legacy_blob_now == seed_info['blob_bytes']

    # 仅含原始 schema 的最小旧库也要能打开。
    minimal = WORK / 'minimal-legacy.sqlite3'
    BlobStore(minimal)
    minimal_store = Store(minimal)
    minimal_ov = overview_of(minimal_store)
    expected = summarize(fresh_state())
    assert canonical(minimal_ov) == canonical(expected), '最小旧库迁移形状错误'
    info('最小旧库（仅 berth 空快照）', '可打开，overview 保持空结构')
    return migrated, new_store


def fresh_state():
    from berth.storage import fresh
    return fresh()


# ---------------------------------------------------------------------------
# 阶段 3：同一短操作流在重构前后的实际读写范围
# ---------------------------------------------------------------------------

def run_scope_stream(store, dataset_id, sink):
    """在一份种子副本上执行同一条短操作流；每个动作记录 Scope 与耗时。"""

    def measure(tag, kind, fn, write=True):
        meter = []
        t0 = time.perf_counter()
        result = store.perform(fn, write=write, meter=meter, label=tag)
        ms = (time.perf_counter() - t0) * 1000
        sink.append({'tag': tag, 'kind': kind, 'scope': meter[0], 'ms': ms})
        return result

    measure('node-scope', 'node',
            lambda s: ACTIONS['node'](s, {'name': 'scope-node', 'capacity': 1000}))
    measure('node-exp', 'node',
            lambda s: ACTIONS['node'](s, {'name': 'exp-node', 'capacity': 1000}))
    run = measure('run-create', 'run',
                  lambda s: ACTIONS['run'](s, {'dataset': dataset_id, 'rounds': 3,
                                               'rate': 0.05, 'shard_size': SHARD}))
    rid = run['id']

    # 先占第一片、短租期；推进时钟使其过期；再以 attempt=2 重新领取并提交。
    first = measure('claim-expire-1', 'claim',
                    lambda s: ACTIONS['claim'](s, {'run': rid, 'node': 'exp-node', 'ttl': 1}))
    advance = measure('advance-expire', 'advance',
                      lambda s: ACTIONS['advance'](s, {'steps': 2}))
    assert len(advance['expired']) == 1
    second = measure('claim-expire-2', 'claim',
                     lambda s: ACTIONS['claim'](s, {'run': rid, 'node': 'exp-node', 'ttl': 1000}))
    assert second['attempt'] == first['attempt'] + 1
    measure('submit-first', 'submit',
            lambda s: ACTIONS['submit'](s, {'run': rid, 'shard': second['id'],
                                            'node': 'exp-node', 'attempt': second['attempt']}))
    # 顺序完成本轮其余分片。
    for i in range(2, SHARDS_PER_ROUND + 1):
        tag = f'claim-shard-{i}'
        shard = measure(tag, 'claim',
                        lambda s, i=i: ACTIONS['claim'](
                            s, {'run': rid, 'node': 'scope-node', 'ttl': 1000}))
        measure(f'submit-shard-{i}', 'submit',
                lambda s, shard=shard: ACTIONS['submit'](
                    s, {'run': rid, 'shard': shard['id'], 'node': 'scope-node',
                        'attempt': shard['attempt']}))
    committed = measure('commit-round1', 'commit',
                        lambda s: ACTIONS['commit'](s, {'run': rid}))
    assert committed['completed'] == 1 and committed['history'][0]['gradient']['n'] == TRAIN
    measure('overview', 'overview', lambda s: summarize(s), write=False)
    return rid


def phase_scope_comparison(seed_info):
    section('阶段 3 · 重构前后同一短操作流的实际读取/写入范围（字节为逻辑载荷）')
    before_path = WORK / 'scope-before.sqlite3'
    after_path = WORK / 'scope-after.sqlite3'
    shutil.copy2(seed_info['seed'], before_path)
    shutil.copy2(seed_info['seed'], after_path)

    before_records = []
    after_records = []
    before_store = BlobStore(before_path)
    after_store = Store(after_path)  # 迁移副本
    rid_before = run_scope_stream(before_store, seed_info['dataset'], before_records)
    rid_after = run_scope_stream(after_store, seed_info['dataset'], after_records)
    assert rid_before == rid_after == 'R0002', (rid_before, rid_after)

    # 同一条短操作流之后，两种持久化实现的完整概况必须逐值一致。
    before_ov = before_store.perform(summarize, write=False)
    after_ov = after_store.perform(summarize, write=False)
    assert canonical(before_ov) == canonical(after_ov), '短操作流后两实现 overview 不一致'
    info('短操作流后 overview  parity', '旧 blob 实现与新规范化实现的完整概况 canonical 完全相等')

    bmap = {r['tag']: r for r in before_records}
    amap = {r['tag']: r for r in after_records}
    headline = ['claim-expire-1', 'submit-first', 'advance-expire',
                'commit-round1', 'overview']
    label_cn = {'claim-expire-1': '领取 claim（首个短操作）',
                'submit-first': '提交 submit（过期重领片）',
                'advance-expire': '推进时钟 advance（含 1 片回收）',
                'commit-round1': '轮次归约 commit（边界+新轮分片）',
                'overview': '概况 overview（读，返回原结构）'}

    print(f"  {'操作':<34}{'侧':<6}{'读取':>12}{'写入':>12}{'读行':>7}{'写行':>7}{'SQL':>5}{'耗时ms':>9}")
    report = {'headline': [], 'stream_totals': {}}
    for tag in headline:
        br, ar = bmap[tag], amap[tag]
        bs, as_ = br['scope'], ar['scope']
        for side, rec, sc in (('旧', br, bs), ('新', ar, as_)):
            print(f"  {label_cn[tag] if side == '旧' else '':<34}{side:<6}"
                  f"{kb(sc.read_bytes):>12}{kb(sc.write_bytes):>12}"
                  f"{sc.read_rows:>7}{sc.write_rows:>7}{sc.statements:>5}{rec['ms']:>9.2f}")
        shrink_r = (1 - as_.read_bytes / max(1, bs.read_bytes)) * 100
        shrink_w = (1 - as_.write_bytes / max(1, bs.write_bytes)) * 100
        print(f"  {'':<34}{'缩减':<6}{'读 -%5.1f%%' % shrink_r:>12}"
              f"{'写 -%5.1f%%' % shrink_w:>12}")
        report['headline'].append({
            'tag': tag, 'label': label_cn[tag],
            'before': {'read_bytes': bs.read_bytes, 'write_bytes': bs.write_bytes,
                       'read_rows': bs.read_rows, 'write_rows': bs.write_rows,
                       'statements': bs.statements, 'ms': br['ms']},
            'after': {'read_bytes': as_.read_bytes, 'write_bytes': as_.write_bytes,
                      'read_rows': as_.read_rows, 'write_rows': as_.write_rows,
                      'statements': as_.statements, 'ms': ar['ms']}})

    def totals(records):
        return {k: sum(r['scope'].__dict__[k] for r in records)
                for k in ('read_bytes', 'write_bytes', 'read_rows', 'write_rows', 'statements')}
    bt, at = totals(before_records), totals(after_records)
    print('\n  整条短操作流合计（建节点/建运行/9 次领取/8 次提交/推进/归约/概况）：')
    print(f"  {'侧':<6}{'读取合计':>14}{'写入合计':>14}{'读行':>8}{'写行':>8}{'SQL语句':>9}")
    for side, t in (('旧', bt), ('新', at)):
        print(f"  {side:<6}{kb(t['read_bytes']):>14}{kb(t['write_bytes']):>14}"
              f"{t['read_rows']:>8}{t['write_rows']:>8}{t['statements']:>9}")
    report['stream_totals'] = {'before': bt, 'after': at,
                               'ops': len(before_records)}

    print('\n  数据库文件与分页分布（dbstat）：')
    for name, path in (('重构前副本', before_path), ('重构后副本', after_path),
                       ('迁移库', WORK / 'migrated.sqlite3')):
        rows, integrity = page_distribution(path)
        top = ', '.join(f'{t}:{s / 1024:.0f}KiB' for t, s in rows[:6])
        info(name, f'文件 {kb(file_sizes(path))}，integrity={integrity}；分页 {top}')
    report['files'] = {name: {'bytes': file_sizes(path)}
                       for name, path in (('before', before_path), ('after', after_path))}
    return report


# ---------------------------------------------------------------------------
# 阶段 4/5：HTTP 并发争用 + 提交与读取并发
# ---------------------------------------------------------------------------

def phase_http_concurrency():
    section('阶段 4 · 两个运行同时争用同一节点（真实 HTTP + 线程）')
    db_path = WORK / 'concurrency.sqlite3'
    service = server(str(db_path), 0)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{service.server_port}/api/berth/'
    try:
        status, data = http_call(base, 'dataset', CONTENTION_BODY)
        assert status == 200, data
        dataset_id = data['id']
        status, node = http_call(base, 'node', {'name': '争用', 'capacity': 1000})
        assert status == 200, node
        status, run_a = http_call(base, 'run', {'dataset': dataset_id, 'rounds': 10,
                                               'rate': 0.05, 'shard_size': 2})
        assert status == 200, run_a
        status, run_b = http_call(base, 'run', {'dataset': dataset_id, 'rounds': 10,
                                               'rate': 0.05, 'shard_size': 2})
        assert status == 200, run_b
        a_id, b_id = run_a['id'], run_b['id']
        info('争用运行', f'{a_id} 与 {b_id}（各 {len(run_a["shards"])} 片/轮），共享节点「争用」')

        # 4.1 20 线程突发同时领取，一半打 A 一半打 B。
        barrier = threading.Barrier(20)
        burst = []
        burst_lock = threading.Lock()

        def burst_claim(i):
            rid = a_id if i % 2 == 0 else b_id
            barrier.wait()
            st, payload = http_call(base, 'claim',
                                    {'run': rid, 'node': '争用', 'ttl': 10})
            with burst_lock:
                burst.append((i, rid, st, payload))

        with ThreadPoolExecutor(max_workers=20) as pool:
            list(pool.map(burst_claim, range(20)))
        winners = [r for r in burst if r[2] == 200]
        losers = [r for r in burst if r[2] == 400]
        assert len(winners) == 1, f'突发争用应恰有 1 个成功，实际 {len(winners)}'
        assert len(losers) == 19
        assert all('在途分片' in r[3].get('error', '') for r in losers), \
            [r[3] for r in losers[:3]]
        conn = sqlite3.connect(str(db_path))
        active = conn.execute(
            "SELECT run_id, shard_id FROM shard WHERE node='争用' AND status='leased'"
        ).fetchall()
        conn.close()
        assert len(active) == 1, f'数据库中有效领取数应为 1，实际 {active}'
        w_i, w_run, _st, w_shard = winners[0]
        info('20 线程突发', f'唯一成功：线程 {w_i} → 运行 {w_run} 分片 {w_shard["id"]}'
                            f'（attempt={w_shard["attempt"]}）；其余 19 个收到 400「节点已有在途分片」')
        info('数据库级不变量', f'shard 表部分唯一索引 ux_shard_active_node 下 active 行 = {active}')
        st, submitted = http_call(base, 'submit', {'run': w_run, 'shard': w_shard['id'],
                                                  'node': '争用', 'attempt': w_shard['attempt']})
        assert st == 200, submitted

        # 4.2 12 轮双跑严格同时竞争，每轮一胜一负，胜者提交释放节点。
        wins = {a_id: 0, b_id: 0}
        for round_no in range(12):
            race_barrier = threading.Barrier(2)
            outcomes = []
            olock = threading.Lock()

            def race(rid):
                race_barrier.wait()
                st, payload = http_call(base, 'claim',
                                        {'run': rid, 'node': '争用', 'ttl': 10})
                with olock:
                    outcomes.append((rid, st, payload))

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(race, [a_id, b_id]))
            ok = [o for o in outcomes if o[1] == 200]
            bad = [o for o in outcomes if o[1] == 400]
            assert len(ok) == 1 and len(bad) == 1, outcomes
            assert '在途分片' in bad[0][2].get('error', '')
            win_rid, _st, win_shard = ok[0]
            wins[win_rid] += 1
            st, submitted = http_call(base, 'submit', {'run': win_rid,
                                                        'shard': win_shard['id'],
                                                        'node': '争用',
                                                        'attempt': win_shard['attempt']})
            assert st == 200, submitted
            conn = sqlite3.connect(str(db_path))
            active_n = conn.execute(
                "SELECT COUNT(*) FROM shard WHERE node='争用' AND status='leased'"
            ).fetchone()[0]
            conn.close()
            assert active_n == 0, f'第 {round_no + 1} 轮结束后节点应空闲'
        info('12 轮同时竞争', f'每轮恰一胜一负且败者均被领域规则拒绝；胜方分布 {wins}；'
                              f'每轮提交后 active 领取归零')

        phase_commit_while_reading(base, db_path, dataset_id, service)
        return service, thread, db_path
    except Exception:
        service.shutdown()
        thread.join(timeout=5)
        service.server_close()
        raise


def phase_commit_while_reading(base, db_path, dataset_id, service):
    section('阶段 5 · 一边在运行 W 上提交轮次，一边读取另一运行 R / 概况')
    http_call(base, 'node', {'name': '写者', 'capacity': 1000})
    http_call(base, 'node', {'name': '读者', 'capacity': 1000})
    _, run_r = http_call(base, 'run', {'dataset': dataset_id, 'rounds': 2,
                                       'rate': 0.05, 'shard_size': 4})
    r_id = run_r['id']
    _, run_w = http_call(base, 'run', {'dataset': dataset_id, 'rounds': 3,
                                       'rate': 0.05, 'shard_size': 1})
    w_id = run_w['id']
    # 先把 R 完整跑完两轮，使其拥有历史梯度（“另一个有历史的运行”）。
    r_commits, r_final = drive_run_http(base, r_id, '读者')
    assert r_final['status'] == 'complete' and len(r_commits) == 2
    info('读取目标 R', f'{r_id} 已完成 2 轮（每轮 {CONTENTION_TRAIN // 4} 片），'
                       f'history={len(r_final["history"])} 条')
    info('写入目标 W', f'{w_id} 计划 3 轮、每轮 {CONTENTION_TRAIN} 个单片分片（shard_size=1）')

    reader_store = Store(str(db_path))
    stop = threading.Event()
    stats = {'overview_ok': 0, 'overview_err': 0, 'scoped_ok': 0, 'scoped_err': 0,
             'ov_ms': [], 'scoped_ms': [], 'scoped_scope': None, 'r_history_seen': 0}

    def read_run_full(state, rid):
        run = state['runs'][rid]
        state.attach_history(run)
        return run

    def overview_reader():
        while not stop.is_set():
            t0 = time.perf_counter()
            st, ov = http_call(base, 'overview')
            stats['ov_ms'].append((time.perf_counter() - t0) * 1000)
            if st == 200:
                stats['overview_ok'] += 1
            else:
                stats['overview_err'] += 1
                if len(stats.setdefault('errors', [])) < 10:
                    stats['errors'].append(('overview', ov))
                time.sleep(0.02)

    def scoped_reader():
        while not stop.is_set():
            meter = []
            t0 = time.perf_counter()
            try:
                run = reader_store.perform(lambda s: read_run_full(s, r_id),
                                           write=False, meter=meter, label='read-R')
                stats['scoped_ms'].append((time.perf_counter() - t0) * 1000)
                stats['scoped_ok'] += 1
                stats['scoped_scope'] = meter[0]
                stats['r_history_seen'] = len(run['history'])
            except Exception as exc:  # noqa: BLE001
                stats['scoped_err'] += 1
                if len(stats.setdefault('errors', [])) < 10:
                    stats['errors'].append(('scoped', repr(exc)))
                time.sleep(0.02)

    readers = [threading.Thread(target=overview_reader, daemon=True),
               threading.Thread(target=scoped_reader, daemon=True),
               threading.Thread(target=overview_reader, daemon=True)]
    for t in readers:
        t.start()
    time.sleep(0.05)

    writer_errors = []
    w_t0 = time.perf_counter()
    try:
        w_commits, w_final = drive_run_http(base, w_id, '写者')
    except Exception as exc:  # noqa: BLE001
        writer_errors.append(repr(exc))
    w_ms = (time.perf_counter() - w_t0) * 1000
    stop.set()
    for t in readers:
        t.join(timeout=10)

    assert not writer_errors, writer_errors
    assert len(w_commits) == 3 and w_final['status'] == 'complete', w_final['status']
    assert stats['overview_err'] == 0 and stats['scoped_err'] == 0, stats.get('errors')
    assert stats['overview_ok'] > 10 and stats['scoped_ok'] > 5
    assert stats['r_history_seen'] == 2
    sov = stats['scoped_scope']
    info('写入线程', f'W 的 3 轮全部归约并完成，耗时 {w_ms / 1000:.2f} s（{len(w_commits)} 次 commit）')
    info('并发读取线程', f'概况 GET 成功 {stats["overview_ok"]} 次（平均 '
                       f'{sum(stats["ov_ms"]) / len(stats["ov_ms"]):.2f} ms）；'
                       f'R 作用域直读成功 {stats["scoped_ok"]} 次（平均 '
                       f'{sum(stats["scoped_ms"]) / len(stats["scoped_ms"]):.2f} ms）')
    info('一次 R 作用域读的范围', f'读取 {kb(sov.read_bytes)}（run 行+当前分片+2 条历史），'
                                f'写入 0，SQL {sov.statements} 条；不触碰 W 或种子旧运行历史')
    info('并发结论', 'W 的提交事务只写 W 的 run/shard/run_round/event；R 的读事务在 WAL 下'
                     '获得一致快照并与写事务并行完成，双方均无错误')
    return {'writer_ms': w_ms, 'stats': {k: v for k, v in stats.items()
                                        if k not in ('ov_ms', 'scoped_ms', 'scoped_scope', 'errors')},
            'scoped_read_bytes': sov.read_bytes}


# ---------------------------------------------------------------------------
# 阶段 6：重启 / 回滚 / 崩溃恢复 / 制品持久
# ---------------------------------------------------------------------------

def phase_durability(service, thread, db_path):
    section('阶段 6 · 进程重启、失败回滚与 SIGKILL 崩溃恢复')
    service.shutdown()
    thread.join(timeout=5)
    service.server_close()
    info('HTTP 服务', '已优雅关闭（所有操作均已在各自事务提交）')

    restart_store = Store(str(db_path))
    ov = overview_of(restart_store)
    seqs = [e['seq'] for e in ov['events']]
    assert seqs == list(range(1, len(seqs) + 1)), '事件序号必须全局连续且无重复'
    info('重新打开库（模拟进程重启）', f'事件 {len(seqs)} 条，序号 1..{len(seqs)} 连续无重复；'
                                     f'运行 {len(ov["runs"])} 个，制品 {len(ov["artifacts"])} 个')

    # 为阶段 5 中已跑完两轮的 R（争用库上第 3 个运行：A=R0001,B=R0002,
    # R=R0003,W=R0004）保存制品，重启后再评估/预测。
    r_id = 'R0003'
    artifact = call_action(restart_store, 'artifact', {'run': r_id})
    art_id = artifact['id']
    restart_store2 = Store(str(db_path))  # 再次“重启”
    evaluation = call_action(restart_store2, 'evaluate', {'artifact': art_id})
    sample_x = CONTENTION_BODY['rows'][CONTENTION_TRAIN]['x']
    infer = call_action(restart_store2, 'infer',
                        {'artifact': art_id, 'vectors': [sample_x]},
                        write=False)
    assert len(evaluation['rows']) == CONTENTION_HOLDOUT and evaluation['mse'] > 0
    assert abs(infer['predictions'][0] - evaluation['rows'][0]['prediction']) < 1e-12
    info('制品跨重启可用', f'artifact={art_id}，评估 MSE={evaluation["mse"]:.6f}，'
                          f'预测与评估首行一致；制品表共 {len(overview_of(Store(str(db_path)))["artifacts"])} 个')

    # 事务回滚：动作内先写事件再抛异常，必须整体回滚。
    rb_path = WORK / 'rollback.sqlite3'
    rb_store = Store(str(rb_path))

    def failing(state):
        state.record_event('注入失败', 'RX', {'uncommitted': True})
        raise RuntimeError('故意注入的失败')

    try:
        rb_store.perform(failing)
        raise AssertionError('注入异常未传播')
    except RuntimeError as exc:
        assert '故意注入' in str(exc)
    rb_ov = overview_of(Store(str(rb_path)))
    assert rb_ov['events'] == [], '回滚后不得留下事件'
    info('事务内异常回滚', '未提交的 event 插入随 ROLLBACK 撤销，重开后事件数为 0、无重复')

    # 领域拒绝不产生任何写入。
    call_action(rb_store, 'node', {'name': 'ok-node', 'capacity': 2})
    try:
        call_action(rb_store, 'node', {'name': 'ok-node', 'capacity': 3})
        raise AssertionError('重复节点应被拒绝')
    except Exception as exc:
        assert '已存在' in str(exc)
    try:
        call_action(rb_store, 'claim', {'run': 'R9999', 'node': 'ok-node', 'ttl': 1})
        raise AssertionError('未知运行应被拒绝')
    except Exception as exc:
        assert '运行不存在' in str(exc)
    rb_ov2 = overview_of(Store(str(rb_path)))
    assert [n['id'] for n in rb_ov2['nodes']] == ['ok-node'] and rb_ov2['events'] == []
    info('领域校验失败', '重复节点/未知运行均 400 式拒绝，节点仍只有 1 个、事件仍为 0')

    # SIGKILL 崩溃：子进程在未提交事务中插入 seq=999 后被 kill -9。
    crash_path = WORK / 'crash.sqlite3'
    Store(str(crash_path))  # 以新 schema 建库建表
    child_code = (
        'import sqlite3,sys,time;'
        'db=sqlite3.connect(sys.argv[1], isolation_level=None, timeout=30);'
        "db.execute('PRAGMA busy_timeout=30000');"
        "db.execute('BEGIN IMMEDIATE');"
        "db.execute(\"INSERT INTO event(seq,clock,kind,run_id,detail) "
        "VALUES(999,0,'crash','RX','{}')\");"
        "print('ready', flush=True); time.sleep(30)")
    child = subprocess.Popen([sys.executable, '-I', '-c', child_code, str(crash_path)],
                            stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == 'ready'
    child.kill()
    child.wait(timeout=10)
    recovered = Store(str(crash_path))
    conn = recovered.connect()
    integrity = conn.execute('PRAGMA integrity_check').fetchone()[0]
    ghost = conn.execute('SELECT COUNT(*) FROM event WHERE seq=999').fetchone()[0]
    conn.close()
    crash_ov = overview_of(recovered)
    assert integrity == 'ok' and ghost == 0 and crash_ov['events'] == []
    info('SIGKILL 崩溃恢复', f'子进程被 kill -9 后 integrity_check={integrity}，'
                            f'未提交的 seq=999 事件不存在（ghost={ghost}），库可正常打开')


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    # 演示脚本自己打印阶段报告，关闭 HTTP 访问日志的逐行输出（服务端异常仍会打印）。
    from http.server import BaseHTTPRequestHandler
    BaseHTTPRequestHandler.log_message = lambda *args, **kwargs: None
    print('梯舱持久化层重构演示 · 工作目录', WORK)
    seed_info = phase_seed_legacy()
    phase_migration(seed_info)
    scope_report = phase_scope_comparison(seed_info)
    service, thread, db_path = phase_http_concurrency()
    phase_durability(service, thread, db_path)

    report_path = WORK / 'persistence-report.json'
    report_path.write_text(json.dumps(scope_report, ensure_ascii=False, indent=2),
                           encoding='utf-8')
    section('全部演示与不变量校验通过')
    info('计量 JSON 报告', report_path)
    info('留存的数据库', WORK)
    print('\n复现命令: python3 -m examples.persistence_demo')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        print(f'\n演示失败，工作目录保留在: {WORK}', file=sys.stderr)
        sys.exit(1)
