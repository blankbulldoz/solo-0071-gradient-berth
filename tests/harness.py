"""冗余执行裁决演示与断言测试共用的内存事务夹具。

直接调用与 HTTP 路由相同的领域动作（berth.routes.ACTIONS），不经过网络，
使脚本既能逐步打印裁决过程，也能对状态与事件序列做精确断言。
"""
from berth.storage import fresh
from berth.routes import ACTIONS
from berth.errors import DomainError


class Harness:
    def __init__(self):
        self.state = fresh()

    def call(self, action, **body):
        return ACTIONS[action](self.state, body)

    def reject(self, action, **body):
        try:
            self.call(action, **body)
        except DomainError as exc:
            return str(exc)
        raise AssertionError(f'动作 {action} 应被领域规则拒绝，但成功了')

    def events(self, kind, run=None):
        return [e for e in self.state['events']
                if e['kind'] == kind and (run is None or e['run'] == run)]

    def shard(self, run_key, shard_id):
        return next(s for s in self.state['runs'][run_key]['shards'] if s['id'] == shard_id)

    def run(self, run_key):
        return self.state['runs'][run_key]

    @property
    def clock(self):
        return self.state['clock']


def make_dataset(h, train_rows=5, holdout_rows=2):
    rows = [{'id': f'g{i}', 'split': 'train', 'x': [i / 3, 1.0 - i / 8], 'y': i / 4 + 1}
            for i in range(train_rows)]
    rows += [{'id': f'h{i}', 'split': 'holdout', 'x': [1.0, i], 'y': 2.0 + i}
             for i in range(holdout_rows)]
    return h.call('dataset', features=['响应', '变化'], rows=rows)


def make_nodes(h, capacities):
    for name, capacity in capacities:
        h.call('node', name=name, capacity=capacity)


def submit_lease(h, run_key, shard_id, lease):
    return h.call('submit', run=run_key, shard=shard_id,
                  node=lease['node'], attempt=lease['attempt'])
