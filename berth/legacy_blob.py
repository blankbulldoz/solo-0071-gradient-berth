"""重构前的整份快照持久化实现（R1 对比基准）。

这是 ``berth.storage`` 重构前的逐行等价版本：全部领域状态序列化进
``berth`` 表单行 JSON，每次 ``perform`` 读取整份 blob，写操作再把整份
状态规范化后写回。生产 HTTP 路径已改用 :mod:`berth.storage` 的按聚合拆分
实现；本模块仅被 ``examples.persistence_demo`` 等前后对比/迁移脚本引用，
用来在同一种子旧库上度量重构前后的真实读写范围。
"""

import json
import sqlite3

from .identity import canonical


def fresh():
    return {'clock': 0, 'next_run': 1, 'datasets': {}, 'nodes': {},
            'runs': {}, 'artifacts': {}, 'evaluations': {}, 'events': []}


class BlobScope:
    """与新存储 :class:`berth.storage.Scope` 同形的计量记录。"""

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
            'read_bytes': 0, 'write_bytes': 0,
            'read_rows': 0, 'write_rows': 0})

    def read_blob(self, table, text):
        size = len(text.encode('utf-8'))
        self.read_bytes += size
        self.read_rows += 1
        bucket = self._bucket(table)
        bucket['read_bytes'] += size
        bucket['read_rows'] += 1

    def write_blob(self, table, text):
        size = len(text.encode('utf-8'))
        self.write_bytes += size
        self.write_rows += 1
        bucket = self._bucket(table)
        bucket['write_bytes'] += size
        bucket['write_rows'] += 1

    def statement(self, sql):
        head = sql.lstrip().upper()
        if head.startswith(('BEGIN', 'COMMIT', 'ROLLBACK', 'PRAGMA')):
            return
        self.statements += 1


class BlobStore:
    """重构前的单 blob ``Store``，接口与旧版完全一致。"""

    def __init__(self, path):
        self.path = path
        with self.connect() as db:
            db.execute(
                'CREATE TABLE IF NOT EXISTS berth (id INTEGER PRIMARY KEY, state TEXT NOT NULL)')
            db.execute('INSERT OR IGNORE INTO berth VALUES (1,?)',
                       (canonical(fresh()),))

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def perform(self, fn, write=True, *, meter=None, label=''):
        scope = BlobScope(label)
        with self.connect() as db:
            db.set_trace_callback(scope.statement)
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            row = db.execute('SELECT state FROM berth WHERE id=1').fetchone()
            state_text = row[0]
            scope.read_blob('berth', state_text)
            state = json.loads(state_text)
            result = fn(state)
            if write:
                new_text = canonical(state)
                db.execute('UPDATE berth SET state=? WHERE id=1', (new_text,))
                scope.write_blob('berth', new_text)
            if meter is not None:
                meter.append(scope)
            return result
