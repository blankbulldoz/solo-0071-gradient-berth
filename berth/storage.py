import sqlite3
from .identity import canonical
import json


def fresh():
    return {'clock':0,'next_run':1,'next_drain':1,'datasets':{},'nodes':{},'runs':{},'artifacts':{},'evaluations':{},'drains':{},'events':[]}


def migrate(state):
    """补齐历史快照缺失的状态切片，保证旧库可继续使用。"""
    state.setdefault('next_drain', 1)
    state.setdefault('drains', {})
    return state


class Store:
    def __init__(self,path):
        self.path=path
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS berth (id INTEGER PRIMARY KEY, state TEXT NOT NULL)')
            db.execute('INSERT OR IGNORE INTO berth VALUES (1,?)',(canonical(fresh()),))

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def perform(self, fn, write=True):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            state=migrate(json.loads(db.execute('SELECT state FROM berth WHERE id=1').fetchone()[0]))
            result=fn(state)
            if write:
                db.execute('UPDATE berth SET state=? WHERE id=1',(canonical(state),))
            return result
