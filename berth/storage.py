"""持久化层：按聚合职责拆分的 SQLite 表 + 事务内工作单元。

重构前 ``Store`` 把整份领域状态（所有运行、每轮历史及其中的分片快照、全部
事件）序列化进 ``berth`` 表的单行 JSON，任何短操作都要读、改写整份快照。

现在状态按增长责任拆分到独立表：

* ``meta``        全局标量（逻辑时钟、下一运行序号、schema 版本）；
* ``dataset``     冻结训练集文档（只登记、不变化）；
* ``node``        工作节点文档与容量列；
* ``run``         每个运行一行：计划、当前模型、轮次/状态等当前事实；
* ``run_round``  每个已提交轮次一行：梯度、更新后模型与当轮分片快照；
* ``shard``      每个轮次的每个分片一行（含领取列），
                  部分唯一索引 ``ux_shard_active_node`` 在数据库层面保证
                  “同一节点全局至多一个有效领取”，跨运行也成立；
* ``artifact``    内容寻址模型制品；
* ``evaluation``  留出评估结果；
* ``event``       全局单调序号的事件序列。

每次 HTTP 操作仍是一个事务：写操作 ``BEGIN IMMEDIATE`` 全局串行化，工作单元
只加载、回写本次操作触及的聚合；事件序号在写锁内取 ``MAX(seq)+1``，与旧实现
的全局事件顺序一致。读操作使用延迟事务，在 WAL 下可与写事务并发。

旧版单 blob 库（``berth(id=1, state=<json>)``）在首次打开时一次性迁移到上述
表，旧 ``berth`` 表保留不删，保证既有 SQLite 文件可继续打开并可核对。
"""

import json
import sqlite3

from .identity import canonical
from .errors import DomainError

SCHEMA_VERSION = 2

#: 运行文档中属于“当前事实”的键；``shards`` 归 ``shard`` 表，``history`` 归
#: ``run_round`` 表，均不重复内嵌进 ``run.doc``。
RUN_SCALAR_KEYS = ('id', 'plan', 'round', 'completed', 'model', 'status', 'parent')

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset (
    id  TEXT PRIMARY KEY,
    doc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS node (
    id       TEXT PRIMARY KEY,
    doc      TEXT NOT NULL,
    capacity INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS run (
    id        TEXT PRIMARY KEY,
    seq       INTEGER NOT NULL UNIQUE,
    status    TEXT NOT NULL,
    round     INTEGER NOT NULL,
    completed INTEGER NOT NULL,
    parent    TEXT,
    doc       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_round (
    run_id TEXT NOT NULL,
    round  INTEGER NOT NULL,
    doc    TEXT NOT NULL,
    PRIMARY KEY (run_id, round)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS shard (
    run_id    TEXT NOT NULL,
    shard_id  TEXT NOT NULL,
    round     INTEGER NOT NULL,
    pos       INTEGER NOT NULL,
    status    TEXT NOT NULL,
    node      TEXT,
    attempt   INTEGER NOT NULL DEFAULT 0,
    deadline  INTEGER,
    doc       TEXT NOT NULL,
    PRIMARY KEY (run_id, shard_id)
) WITHOUT ROWID;

-- 全局不变量：任何节点在所有运行中至多有一个 active（leased）领取。
CREATE UNIQUE INDEX IF NOT EXISTS ux_shard_active_node
    ON shard(node) WHERE status = 'leased';
CREATE INDEX IF NOT EXISTS ix_shard_status ON shard(status);
CREATE INDEX IF NOT EXISTS ix_shard_due ON shard(status, deadline);
CREATE INDEX IF NOT EXISTS ix_shard_run_round ON shard(run_id, round, pos);
CREATE INDEX IF NOT EXISTS ix_run_status ON run(status);

CREATE TABLE IF NOT EXISTS artifact (
    id  TEXT PRIMARY KEY,
    doc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation (
    id  TEXT PRIMARY KEY,
    doc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS event (
    seq    INTEGER PRIMARY KEY,
    clock  INTEGER NOT NULL,
    kind   TEXT NOT NULL,
    run_id TEXT,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_event_run ON event(run_id, seq);
"""


def fresh():
    """重构前的空状态形状，保留给直接使用状态字典的调用方与测试。"""
    return {'clock': 0, 'next_run': 1, 'datasets': {}, 'nodes': {},
            'runs': {}, 'artifacts': {}, 'evaluations': {}, 'events': []}


class Scope:
    """一次操作实际经过持久层的逻辑读写范围计量（字节按 UTF-8 计）。"""

    def __init__(self, label=''):
        self.label = label
        self.read_bytes = 0
        self.write_bytes = 0
        self.read_rows = 0
        self.write_rows = 0
        self.statements = 0
        self.tables = {}

    def _bucket(self, table):
        return self.tables.setdefault(table, {
            'read_bytes': 0, 'write_bytes': 0, 'read_rows': 0, 'write_rows': 0})

    def read(self, table, payload=None, rows=1):
        self.read_rows += rows
        bucket = self._bucket(table)
        bucket['read_rows'] += rows
        if payload is not None:
            size = len(payload.encode('utf-8')) if isinstance(payload, str) else len(str(payload).encode('utf-8'))
            self.read_bytes += size
            bucket['read_bytes'] += size

    def write(self, table, payload, rows=1):
        text = payload if isinstance(payload, str) else canonical(payload)
        size = len(text.encode('utf-8'))
        self.write_rows += rows
        bucket = self._bucket(table)
        bucket['write_rows'] += rows
        self.write_bytes += size
        bucket['write_bytes'] += size

    def statement(self, sql):
        head = sql.lstrip().upper()
        if head.startswith(('BEGIN', 'COMMIT', 'ROLLBACK', 'PRAGMA')):
            return
        self.statements += 1


def _run_id_seq(run_id):
    """``R0001`` -> 1；无法解析时退化为稳定的大序号由调用方覆盖。"""
    digits = ''.join(ch for ch in str(run_id) if ch.isdigit())
    return int(digits) if digits else 0


class _DocMap:
    """以主键存取整份 JSON 文档的集合（dataset / artifact / evaluation）。

    文档在事务内缓存；提交时按规范化文本与载入原文比对，只回写真正变化的行。
    """

    def __init__(self, state, table):
        self.state = state
        self.db = state.db
        self.scope = state.scope
        self.table = table
        self._cache = {}
        self._raw = {}

    def _fetch_raw(self, key):
        row = self.db.execute(
            f'SELECT doc FROM {self.table} WHERE id = ?', (key,)).fetchone()
        if row is None:
            return None
        self.scope.read(self.table, row[0], 1)
        return row[0]

    def __getitem__(self, key):
        if key not in self._cache:
            raw = self._fetch_raw(key)
            if raw is None:
                raise KeyError(key)
            self._raw[key] = raw
            self._cache[key] = json.loads(raw)
        return self._cache[key]

    def __setitem__(self, key, doc):
        self._cache[key] = doc
        self._raw.setdefault(key, None)

    def __contains__(self, key):
        if key in self._cache:
            return True
        row = self.db.execute(
            f'SELECT 1 FROM {self.table} WHERE id = ?', (key,)).fetchone()
        self.scope.read(self.table, '1', 1)
        return row is not None

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def _db_keys(self):
        # 与旧实现 canonical(sort_keys=True) 落盘后再 json.loads 的字典迭代
        # 顺序保持一致：集合按主键字典序（节点名/内容指纹/运行号均为稳定键）。
        return [r[0] for r in self.db.execute(
            f'SELECT id FROM {self.table} ORDER BY id').fetchall()]

    def keys(self):
        keys = self._db_keys()
        for key in self._cache:
            if self._raw.get(key) is None and key not in keys:
                keys.append(key)
        return keys

    def values(self):
        rows = self.db.execute(
            f'SELECT id, doc FROM {self.table} ORDER BY id').fetchall()
        for key, raw in rows:
            self.scope.read(self.table, raw, 1)
            if key not in self._cache:
                self._raw[key] = raw
                self._cache[key] = json.loads(raw)
        return [self._cache[key] for key in self.keys()]

    def flush(self):
        for key, doc in list(self._cache.items()):
            new_text = canonical(doc)
            old_text = self._raw.get(key)
            if old_text is not None and new_text == old_text:
                continue
            self.db.execute(
                f'INSERT INTO {self.table}(id, doc) VALUES (?, ?) '
                f'ON CONFLICT(id) DO UPDATE SET doc = excluded.doc',
                (key, new_text))
            self.scope.write(self.table, new_text, 1)
            self._raw[key] = new_text


class _NodeMap(_DocMap):
    def __init__(self, state):
        super().__init__(state, 'node')

    def flush(self):
        for key, doc in list(self._cache.items()):
            new_text = canonical(doc)
            old_text = self._raw.get(key)
            if old_text is not None and new_text == old_text:
                continue
            capacity = int(doc.get('capacity', 0))
            self.db.execute(
                'INSERT INTO node(id, doc, capacity) VALUES (?, ?, ?) '
                'ON CONFLICT(id) DO UPDATE SET doc = excluded.doc, '
                'capacity = excluded.capacity',
                (key, new_text, capacity))
            self.scope.write('node', new_text, 1)
            self._raw[key] = new_text


class _RunMap:
    """运行集合：run 文档与当前轮 shard 行分开装载/回写，历史按需装载。"""

    def __init__(self, state):
        self.state = state
        self.db = state.db
        self.scope = state.scope
        self._cache = {}        # run_id -> 组装后的 run 字典
        self._raw = {}          # run_id -> run.doc 原文
        self._shard_cache = {}  # (run_id, shard_id) -> 记录

    # ---- 装载 -----------------------------------------------------------

    def _load_run_row(self, run_id):
        row = self.db.execute(
            'SELECT id, seq, status, round, completed, parent, doc '
            'FROM run WHERE id = ?', (run_id,)).fetchone()
        if row is None:
            return None
        self.scope.read('run', row[6], 1)
        return row

    def _load_current_shards(self, run_id, round_no):
        rows = self.db.execute(
            'SELECT shard_id, round, pos, doc FROM shard '
            'WHERE run_id = ? AND round = ? ORDER BY pos',
            (run_id, round_no)).fetchall()
        shards = []
        for shard_id, rnd, pos, raw in rows:
            self.scope.read('shard', raw, 1)
            shard = json.loads(raw)
            self._shard_cache[(run_id, shard_id)] = {
                'raw': raw, 'doc': shard, 'round': rnd, 'pos': pos}
            shards.append(shard)
        return shards

    @staticmethod
    def _assemble(scalar, shards, history):
        return {
            'id': scalar['id'],
            'plan': scalar['plan'],
            'round': scalar['round'],
            'completed': scalar['completed'],
            'model': scalar['model'],
            'status': scalar['status'],
            'history': history,
            'shards': shards,
            'parent': scalar.get('parent'),
        }

    def _load_live_shards(self, run_id, scalar):
        # 领域不变量：运行到达 complete 时 barrier 把 run['shards'] 清空，
        # 最后一轮的分片快照只保存在 run_round 历史中；因此完成运行不再
        # 从 shard 表复活最后一轮的 done 行。running/paused 才装载当前轮。
        if scalar['status'] == 'complete':
            return []
        return self._load_current_shards(run_id, scalar['round'])

    def __getitem__(self, run_id):
        if run_id in self._cache:
            return self._cache[run_id]
        row = self._load_run_row(run_id)
        if row is None:
            raise KeyError(run_id)
        scalar = json.loads(row[6])
        shards = self._load_live_shards(run_id, scalar)
        run = self._assemble(scalar, shards, [])
        self._cache[run_id] = run
        self._raw[run_id] = row[6]
        return run

    def __setitem__(self, run_id, run):
        self._cache[run_id] = run
        self._raw.setdefault(run_id, None)

    def __contains__(self, run_id):
        if run_id in self._cache:
            return True
        row = self.db.execute('SELECT 1 FROM run WHERE id = ?', (run_id,)).fetchone()
        self.scope.read('run', '1', 1)
        return row is not None

    def get(self, run_id, default=None):
        try:
            return self[run_id]
        except KeyError:
            return default

    def values(self):
        """概况查询：每个运行带当前轮分片与全部轮次历史（原结构）。"""
        rows = self.db.execute(
            'SELECT id, seq, status, round, completed, parent, doc '
            'FROM run ORDER BY id').fetchall()
        result = []
        seen = set()
        for run_id, _seq, _status, _round, _completed, _parent, raw in rows:
            self.scope.read('run', raw, 1)
            scalar = json.loads(raw)
            shards = self._load_live_shards(run_id, scalar)
            history = self._load_history_rows(run_id)
            run = self._assemble(scalar, shards, history)
            self._cache[run_id] = run
            self._raw[run_id] = raw
            seen.add(run_id)
            result.append(run)
        # 同一事务内新建、尚未落库的运行（概况读不会发生，保持完备）。
        for run_id, run in self._cache.items():
            if run_id not in seen:
                result.append(run)
        return result

    def _load_history_rows(self, run_id):
        rows = self.db.execute(
            'SELECT round, doc FROM run_round WHERE run_id = ? ORDER BY round',
            (run_id,)).fetchall()
        history = []
        for _round, raw in rows:
            self.scope.read('run_round', raw, 1)
            history.append(json.loads(raw))
        return history

    def attach_history(self, run):
        run['history'] = self._load_history_rows(run['id'])
        return run['history']

    def record_round(self, run_id, round_no, entry):
        text = canonical(entry)
        self.db.execute(
            'INSERT INTO run_round(run_id, round, doc) VALUES (?, ?, ?) '
            'ON CONFLICT(run_id, round) DO UPDATE SET doc = excluded.doc',
            (run_id, round_no, text))
        self.scope.write('run_round', text, 1)

    # ---- 跨运行的关系查询（替代全量扫描） ------------------------------

    def has_paused_run(self):
        row = self.db.execute('SELECT 1 FROM run WHERE status = \'paused\' LIMIT 1').fetchone()
        self.scope.read('run', '1', 1)
        return row is not None

    def active_lease_exists(self, node_id):
        row = self.db.execute(
            'SELECT 1 FROM shard WHERE node = ? AND status = \'leased\' LIMIT 1',
            (node_id,)).fetchone()
        self.scope.read('shard', '1', 1)
        return row is not None

    def leased_entries(self):
        """返回所有当前有效领取 ``(run_id, shard_dict)``，分片为缓存可变对象。"""
        rows = self.db.execute(
            'SELECT run_id, shard_id, round, pos, doc FROM shard '
            'WHERE status = \'leased\' ORDER BY run_id, pos').fetchall()
        entries = []
        for run_id, shard_id, round_no, pos, raw in rows:
            self.scope.read('shard', raw, 1)
            shard = json.loads(raw)
            key = (run_id, shard_id)
            if key not in self._shard_cache:
                self._shard_cache[key] = {
                    'raw': raw, 'doc': shard, 'round': round_no, 'pos': pos}
            entries.append((run_id, shard))
        return entries

    # ---- 回写 -----------------------------------------------------------

    def _flush_shard(self, run_id, shard, pos=None, round_no=None):
        shard_id = shard['id']
        key = (run_id, shard_id)
        record = self._shard_cache.get(key)
        new_text = canonical(shard)
        if record is not None and new_text == record['raw']:
            return
        lease = shard.get('lease')
        if round_no is None:
            round_no = record['round'] if record else int(str(shard_id).split('.')[0])
        if pos is None:
            pos = record['pos'] if record else 0
        node = lease['node'] if lease else None
        deadline = lease['deadline'] if lease else None
        attempt = int(shard.get('attempt', 0))
        self.db.execute(
            'INSERT INTO shard(run_id, shard_id, round, pos, status, node, '
            'attempt, deadline, doc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) '
            'ON CONFLICT(run_id, shard_id) DO UPDATE SET round = excluded.round, '
            'pos = excluded.pos, status = excluded.status, node = excluded.node, '
            'attempt = excluded.attempt, deadline = excluded.deadline, '
            'doc = excluded.doc',
            (run_id, shard_id, round_no, pos, shard['status'], node,
             attempt, deadline, new_text))
        self.scope.write('shard', new_text, 1)
        self._shard_cache[key] = {
            'raw': new_text, 'doc': shard, 'round': round_no, 'pos': pos}

    def flush(self):
        for run_id, run in list(self._cache.items()):
            scalar_text = canonical(
                {key: run[key] for key in RUN_SCALAR_KEYS if key in run})
            old_text = self._raw.get(run_id)
            if old_text is None or scalar_text != old_text:
                self.db.execute(
                    'INSERT INTO run(id, seq, status, round, completed, parent, doc) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?) '
                    'ON CONFLICT(id) DO UPDATE SET seq = excluded.seq, '
                    'status = excluded.status, round = excluded.round, '
                    'completed = excluded.completed, parent = excluded.parent, '
                    'doc = excluded.doc',
                    (run_id, _run_id_seq(run_id), run['status'], run['round'],
                     run['completed'], run.get('parent'), scalar_text))
                self.scope.write('run', scalar_text, 1)
                self._raw[run_id] = scalar_text
            for pos, shard in enumerate(run.get('shards', [])):
                self._flush_shard(run_id, shard, pos=pos, round_no=run['round'])
        # 时钟回收等路径只经过 leased_entries 装载分片、未装载整个 run。
        for (run_id, _shard_id), record in list(self._shard_cache.items()):
            self._flush_shard(run_id, record['doc'],
                              pos=record['pos'], round_no=record['round'])


class BerthState:
    """传给领域动作的状态门面：保持旧的 ``state['集合']`` 字典式用法。"""

    def __init__(self, db, scope):
        self.db = db
        self.scope = scope
        meta_rows = db.execute('SELECT key, value FROM meta').fetchall()
        meta = dict(meta_rows)
        scope.read('meta', canonical(meta), rows=len(meta_rows))
        self.clock = int(meta.get('clock', 0))
        self.next_run = int(meta.get('next_run', 1))
        self._meta_dirty = {}
        self.datasets = _DocMap(self, 'dataset')
        self.nodes = _NodeMap(self)
        self.runs = _RunMap(self)
        self.artifacts = _DocMap(self, 'artifact')
        self.evaluations = _DocMap(self, 'evaluation')
        self._event_items = None

    # -- 顶层标量与集合路由（兼容领域模块的 state['clock'] 写法） ----------

    def __getitem__(self, key):
        if key == 'clock':
            return self.clock
        if key == 'next_run':
            return self.next_run
        if key == 'events':
            return self.events()
        return getattr(self, key)

    def __setitem__(self, key, value):
        if key == 'clock':
            self.clock = int(value)
            self._meta_dirty['clock'] = self.clock
        elif key == 'next_run':
            self.next_run = int(value)
            self._meta_dirty['next_run'] = self.next_run
        else:
            raise TypeError(f'不支持整体替换状态集合: {key}')

    # -- 事件序列 ----------------------------------------------------------

    def events(self):
        if self._event_items is None:
            rows = self.db.execute(
                'SELECT seq, clock, kind, run_id, detail FROM event ORDER BY seq'
            ).fetchall()
            self._event_items = []
            for seq, clock, kind, run_id, detail in rows:
                self.scope.read('event', detail, 1)
                details = json.loads(detail)
                self._event_items.append(
                    {'seq': seq, 'clock': clock, 'kind': kind,
                     'run': run_id, **details})
        return self._event_items

    def record_event(self, kind, run_id, details):
        # 写事务已持有 IMMEDIATE 锁，MAX(seq)+1 与旧整快照实现的序号语义一致；
        # 事务回滚时插入一并撤销，不会产生重复或空洞之外的问题（序号可复用）。
        seq = self.db.execute('SELECT COALESCE(MAX(seq), 0) + 1 FROM event'
                              ).fetchone()[0]
        detail_text = canonical(details or {})
        self.db.execute(
            'INSERT INTO event(seq, clock, kind, run_id, detail) '
            'VALUES (?, ?, ?, ?, ?)',
            (seq, self.clock, kind, run_id, detail_text))
        event = {'seq': seq, 'clock': self.clock, 'kind': kind,
                 'run': run_id, **(details or {})}
        self.scope.write('event', canonical(event), 1)
        if self._event_items is None:
            self._event_items = []
        self._event_items.append(event)
        return event

    # -- 供领域模块调用的关系型入口 --------------------------------------

    def active_lease_exists(self, node_id):
        return self.runs.active_lease_exists(node_id)

    def has_paused_run(self):
        return self.runs.has_paused_run()

    def leased_entries(self):
        return self.runs.leased_entries()

    def attach_history(self, run):
        return self.runs.attach_history(run)

    def record_round(self, run_id, round_no, entry):
        return self.runs.record_round(run_id, round_no, entry)

    # -- 提交 --------------------------------------------------------------

    def flush(self):
        for key, value in self._meta_dirty.items():
            self.db.execute(
                'INSERT INTO meta(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                (key, value))
            self.scope.write('meta', f'{key}={value}', 1)
        self.datasets.flush()
        self.nodes.flush()
        self.runs.flush()
        self.artifacts.flush()
        self.evaluations.flush()


class Store:
    """SQLite 持久化入口；``perform`` 的签名与重构前保持兼容。"""

    def __init__(self, path):
        self.path = path
        db = sqlite3.connect(path, timeout=30, isolation_level=None)
        try:
            db.execute('PRAGMA busy_timeout = 30000')
            # WAL 让概况/预测等读事务与短写事务并发，且该属性持久保存在库文件中。
            db.execute('PRAGMA journal_mode = WAL')
            db.execute('PRAGMA foreign_keys = ON')
            db.executescript(SCHEMA)
            version = db.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if version is None:
                self._migrate_legacy(db)
        finally:
            db.close()

    def connect(self):
        """打开一个自动提交模式的连接；事务由 :meth:`perform` 显式控制。"""
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute('PRAGMA busy_timeout = 30000')
        db.execute('PRAGMA foreign_keys = ON')
        return db

    # -- 旧库迁移 ----------------------------------------------------------

    def _migrate_legacy(self, db):
        legacy = db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'berth'"
        ).fetchone()
        if legacy is None:
            db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('clock', 0)")
            db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('next_run', 1)")
            db.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (SCHEMA_VERSION,))
            return
        row = db.execute('SELECT state FROM berth WHERE id = 1').fetchone()
        if row is None:
            db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('clock', 0)")
            db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('next_run', 1)")
            db.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (SCHEMA_VERSION,))
            return
        old = json.loads(row[0])
        db.execute('BEGIN IMMEDIATE')
        try:
            self._load_legacy_state(db, old)
            db.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (SCHEMA_VERSION,))
            db.execute('COMMIT')
        except Exception:
            db.execute('ROLLBACK')
            raise

    @staticmethod
    def _load_legacy_state(db, old):
        db.execute('INSERT INTO meta(key, value) VALUES (\'clock\', ?) '
                   'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                   (int(old.get('clock', 0)),))
        db.execute('INSERT INTO meta(key, value) VALUES (\'next_run\', ?) '
                   'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                   (int(old.get('next_run', 1)),))

        for key, data in old.get('datasets', {}).items():
            db.execute('INSERT INTO dataset(id, doc) VALUES (?, ?)',
                       (key, canonical(data)))

        for key, node in old.get('nodes', {}).items():
            db.execute('INSERT INTO node(id, doc, capacity) VALUES (?, ?, ?)',
                       (key, canonical(node), int(node.get('capacity', 0))))

        for run_id, run in old.get('runs', {}).items():
            scalar = {key: run[key] for key in RUN_SCALAR_KEYS if key in run}
            db.execute(
                'INSERT INTO run(id, seq, status, round, completed, parent, doc) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (run_id, _run_id_seq(run_id), run['status'], run['round'],
                 run['completed'], run.get('parent'), canonical(scalar)))
            current_round = run['round']
            for pos, shard in enumerate(run.get('shards', [])):
                lease = shard.get('lease')
                db.execute(
                    'INSERT INTO shard(run_id, shard_id, round, pos, status, '
                    'node, attempt, deadline, doc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (run_id, shard['id'], current_round, pos, shard['status'],
                     lease['node'] if lease else None,
                     int(shard.get('attempt', 0)),
                     lease['deadline'] if lease else None,
                     canonical(shard)))
            for entry in run.get('history', []):
                db.execute(
                    'INSERT INTO run_round(run_id, round, doc) VALUES (?, ?, ?)',
                    (run_id, entry['round'], canonical(entry)))

        for key, artifact in old.get('artifacts', {}).items():
            db.execute('INSERT INTO artifact(id, doc) VALUES (?, ?)',
                       (key, canonical(artifact)))

        for key, evaluation in old.get('evaluations', {}).items():
            db.execute('INSERT INTO evaluation(id, doc) VALUES (?, ?)',
                      (key, canonical(evaluation)))

        for event in old.get('events', []):
            detail = {k: v for k, v in event.items()
                      if k not in ('seq', 'clock', 'kind', 'run')}
            db.execute(
                'INSERT INTO event(seq, clock, kind, run_id, detail) '
                'VALUES (?, ?, ?, ?, ?)',
                (int(event['seq']), int(event['clock']), event['kind'],
                 event.get('run'), canonical(detail)))

    # -- 操作事务 ----------------------------------------------------------

    def perform(self, fn, write=True, *, meter=None, label=''):
        """在单个 SQLite 事务内执行领域动作 ``fn(state)`` 并回写工作单元。

        ``meter`` 若传入列表，本次操作的 :class:`Scope` 会在成功提交后追加进去。
        """
        db = self.connect()
        scope = Scope(label)
        db.set_trace_callback(scope.statement)
        try:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            state = BerthState(db, scope)
            result = fn(state)
            if write:
                state.flush()
            db.execute('COMMIT')
            if meter is not None:
                meter.append(scope)
            return result
        except sqlite3.IntegrityError as exc:
            # 数据库级不变量（如 ux_shard_active_node 的“每节点至多一个有效
            # 领取”）被触发时，整事务回滚并按领域冲突返回 400，而不是连接中断。
            try:
                db.execute('ROLLBACK')
            except sqlite3.Error:
                pass
            raise DomainError('操作与现有持久状态冲突：节点可能已有有效领取或标识重复') from exc
        except Exception:
            try:
                db.execute('ROLLBACK')
            except sqlite3.Error:
                pass
            raise
        finally:
            db.close()
