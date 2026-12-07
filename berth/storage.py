import sqlite3
from .identity import canonical
import json


def fresh():
    return {'clock': 0, 'next_run': 1, 'next_fork': 1, 'datasets': {}, 'nodes': {},
            'runs': {}, 'artifacts': {}, 'evaluations': {}, 'forks': {}, 'fork_reports': {},
            'events': []}


def migrate(state):
    """旧库快照向前兼容：补齐分叉能力引入的顶层结构。"""
    base = fresh()
    for key, value in base.items():
        state.setdefault(key, value if not isinstance(value, (dict, list)) else type(value)())
    return state


class Store:
    def __init__(self, path):
        self.path = path
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS berth (id INTEGER PRIMARY KEY, state TEXT NOT NULL)')
            db.execute('INSERT OR IGNORE INTO berth VALUES (1,?)',(canonical(fresh()),))

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def perform(self, fn, write=True):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            state = json.loads(db.execute('SELECT state FROM berth WHERE id=1').fetchone()[0])
            migrate(state)
            result = fn(state)
            if write:
                db.execute('UPDATE berth SET state=? WHERE id=1',(canonical(state),))
            return result
