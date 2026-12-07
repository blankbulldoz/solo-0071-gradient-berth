"""节点排空与恢复：三类边界场景 + 取消后重新排空的交接证据脚本。

用法（在仓库根目录）::

    python3 -m examples.drain_walk
    python3 examples/drain_walk.py --out-dir evidence

脚本启动两套相互独立的临时? 不——证据库保留在 ``<out-dir>`` 下，便于复查：

* ``drain-scenarios.sqlite3`` / ``drain-scenarios.json``
    场景 S1 排空截止早于领取到期；S2 排空截止晚于领取到期（租约先自然
    到期）；S3 有效提交恰好发生在截止前一个逻辑钟。另含多运行并行推进
    与“一般暂停行为不变”的对照检查。
* ``drain-handover.sqlite3`` / ``drain-handover.json``
    严格按任务时间线：逻辑钟 10 第一次排空（截止 18）→ 12 恢复 →
    13 从另一个运行领取（ttl=12，租约截止 25）→ 15 第二次排空
    （截止 24）→ **重启服务并重新打开同一库** → 推进到 18（第一轮截止
    经过，第二轮领取仍有效）→ 推进到 24（第二轮截止按自己的规则释放，
    其他节点接走，旧持有人再提交得到明确拒绝）。两次维护场次 D0001 /
    D0002 的证据在 JSON 中各自独立成段。

所有断言通过时进程退出码为 0；否则为 1。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from berth.server import server  # noqa: E402

# 与 examples.walk 同一组可复算样本：5 条训练行 + 2 条留出行。
ROWS = [
    {'id': f'g{i}', 'split': 'train' if i < 5 else 'holdout',
     'x': [i / 3, 1.0 - i / 8], 'y': i / 4 + 1}
    for i in range(7)
]
FEATURES = ['响应', '变化']


class Checker:
    def __init__(self, section):
        self.section = section
        self.checks = []
        self.failures = []

    def check(self, name, condition, detail=''):
        ok = bool(condition)
        rec = {'name': name, 'passed': ok, 'detail': str(detail)}
        self.checks.append(rec)
        print(f"  {'✅' if ok else '❌'} [{self.section}] {name}"
              + (f" — {detail}" if (detail and not ok) else ''))
        if not ok:
            self.failures.append(name)
        return ok

    def require(self, name, condition, detail=''):
        if not self.check(name, condition, detail):
            raise AssertionError(f"{self.section} 断言失败: {name} :: {detail}")


class Client:
    """一个指向固定 SQLite 库的 HTTP 服务客户端；close 后可 restart。"""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()
            for suffix in ('-wal', '-shm'):
                p = Path(str(self.db_path) + suffix)
                if p.exists():
                    p.unlink()
        self.service = server(str(self.db_path), 0)
        self.service.RequestHandlerClass.log_message = lambda *a, **k: None
        self.thread = threading.Thread(target=self.service.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.service.server_port}/api/berth/'
        self.clock = 0

    def _request(self, action, payload=None):
        url = self.base + action
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as exc:
            try:
                body = json.load(exc)
            except Exception:
                body = {'error': f'HTTP {exc.code}'}
            return exc.code, body

    def call(self, action, **payload):
        status, data = self._request(action, payload if payload else None)
        if status != 200:
            raise RuntimeError(f"{action} 意外失败 HTTP {status}: {data.get('error')}")
        return data

    def try_call(self, action, **payload):
        status, data = self._request(action, payload if payload else None)
        return {'ok': status == 200, 'status': status,
                'error': data.get('error') if isinstance(data, dict) else str(data),
                'data': data}

    def overview(self):
        return self.call('overview')

    def advance_to(self, target):
        steps = target - self.clock
        if steps <= 0:
            raise ValueError(f'时钟只能前进: 当前 {self.clock}, 目标 {target}')
        result = self.call('advance', steps=steps)
        self.clock = result['clock']
        return result

    def snapshot_clock(self):
        self.clock = self.overview()['clock']
        return self.clock

    def restart(self):
        """关闭服务线程，用同一数据库文件重新启动（模拟进程重启）。"""
        self.service.shutdown()
        self.service.server_close()
        self.thread.join(timeout=10)
        self.service = server(str(self.db_path), 0)
        self.service.RequestHandlerClass.log_message = lambda *a, **k: None
        self.thread = threading.Thread(target=self.service.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.service.server_port}/api/berth/'
        self.snapshot_clock()

    def close(self):
        self.service.shutdown()
        self.service.server_close()
        self.thread.join(timeout=10)


def seed(client, node_specs, run_specs):
    """登记同一训练集、若干节点与运行；返回 dataset id 与 run id 映射。"""
    ds = client.call('dataset', features=FEATURES, rows=ROWS)
    for name, capacity in node_specs:
        client.call('node', name=name, capacity=capacity)
    runs = {}
    for key, spec in run_specs.items():
        run = client.call('run', dataset=ds['id'], **spec)
        runs[key] = run['id']
    return ds['id'], runs


def find_shard(overview, run_id, shard_id):
    run = next(r for r in overview['runs'] if r['id'] == run_id)
    return run, next(s for s in run['shards'] if s['id'] == shard_id)


def find_episode(overview, drain_id):
    return next(e for e in overview['drains'] if e['id'] == drain_id)


def drain_events(overview, drain_id=None, run_id=None, kinds=None):
    out = []
    for e in overview['events']:
        if drain_id is not None and e.get('drain') != drain_id:
            continue
        if run_id is not None and e.get('run') != run_id:
            continue
        if kinds is not None and e['kind'] not in kinds:
            continue
        out.append(e)
    return out


# ---------------------------------------------------------------------------
# 证据包一：三类场景 + 并行推进 + 暂停行为不变
# ---------------------------------------------------------------------------

def run_scenarios(out_dir: Path):
    print('\n' + '=' * 78)
    print('证据包 A：排空截止与领取到期的三类边界场景（+ 并行 / 暂停对照）')
    print('=' * 78)
    db_path = out_dir / 'drain-scenarios.sqlite3'
    client = Client(db_path)
    report = {'package': 'drain-scenarios', 'db': str(db_path), 'sections': {}}
    timeline = []

    def log(clock, text):
        line = f'[钟 {clock:>3}] {text}'
        print(line)
        timeline.append({'clock': clock, 'text': text})

    try:
        _, runs = seed(client,
                       [('S1排空', 3), ('S1接手', 2),
                        ('S2排空', 3), ('S2接手', 2),
                        ('S3排空', 3), ('并行乙', 3), ('暂停节点', 3)],
                       {'RS1': {'rounds': 1, 'rate': 0.05, 'shard_size': 2},
                        'RS2': {'rounds': 1, 'rate': 0.05, 'shard_size': 2},
                        'RS3': {'rounds': 1, 'rate': 0.05, 'shard_size': 2},
                        'RPAR': {'rounds': 2, 'rate': 0.05, 'shard_size': 2},
                        'RPAUSE': {'rounds': 1, 'rate': 0.05, 'shard_size': 2}})
        rs1, rs2, rs3 = runs['RS1'], runs['RS2'], runs['RS3']
        rpar, rpause = runs['RPAR'], runs['RPAUSE']

        # ---- S1：排空截止 6 早于租约到期 10 ---------------------------------
        c = Checker('S1 截止早于到期')
        log(0, f'S1：{rs1} 分片 1.1 由 S1排空 领取，ttl=10 → 租约截止 10')
        s1 = client.call('claim', run=rs1, node='S1排空', ttl=10)
        c.require('初始领取尝试号为 1', s1['attempt'] == 1 and s1['lease']['deadline'] == 10,
                  s1['lease'])

        client.advance_to(2)
        log(2, '请求 S1排空 进入排空，最晚截止时钟 6（早于租约截止 10）')
        d1 = client.call('drain', node='S1排空', deadline=6, note='S1 截止早于领取到期')
        c.require('排空场次编号 D0001', d1['id'] == 'D0001', d1['id'])
        c.check('请求时场次为排空中且带 1 个阻塞',
                d1['status'] == 'draining' and d1['blocker_count'] == 1
                and d1['blockers'][0]['remaining'] == 8, d1['blockers'])

        rej = client.try_call('claim', run=rs1, node='S1排空', ttl=3)
        c.check('排空中节点领取被明确拒绝', not rej['ok'] and rej['status'] == 400
                and '正在排空' in rej['error'], rej['error'])

        log(2, '同一运行的 1.2 由 S1接手 领取并立即提交（证明排空只约束本节点）')
        s1b = client.call('claim', run=rs1, node='S1接手', ttl=20)
        c.check('其他节点仍可领取同运行其他分片', s1b['id'] == '1.2' and s1b['lease']['node'] == 'S1接手')
        client.call('submit', run=rs1, shard='1.2', node='S1接手', attempt=s1b['attempt'])

        r = client.advance_to(6)
        log(6, '推进到排空截止 6：租约自身截止 10 尚未到，应由排空规则强制释放')
        c.check('普通租期回收为空（租约 10 未到期）', r['expired'] == [], r['expired'])
        c.require('产生 1 条 drain_released 审计', len(r['drain_released']) == 1,
                  r['drain_released'])
        ev = r['drain_released'][0]
        c.check('释放事件归属 D0001/RS1/1.1/旧尝试1',
                ev['drain'] == 'D0001' and ev['run'] == rs1 and ev['shard'] == '1.1'
                and ev['attempt'] == 1 and ev['lease_deadline'] == 10
                and ev['drain_deadline'] == 6 and ev['reason'] == 'drain_deadline', ev)

        ov = client.overview()
        _, sh = find_shard(ov, rs1, '1.1')
        ep1 = find_episode(ov, 'D0001')
        c.check('分片回到待发且清空租约（尝试号保留至下次领取递增）',
                sh['status'] == 'waiting' and sh['lease'] is None and sh['attempt'] == 1, sh)
        c.check('场次收敛为 ready：值守人员此刻可维护',
                ep1['status'] == 'ready' and ep1['ready_at'] == 6
                and ep1['maintenance_ready'] is True and ep1['blockers'] == [], ep1)

        old = client.try_call('submit', run=rs1, shard='1.1', node='S1排空', attempt=1)
        c.check('旧持有人在释放后提交得到明确拒绝（分片未在有效领取中）',
                not old['ok'] and '分片未在有效领取中' in old['error'], old['error'])

        log(6, 'S1接手 重新领取被释放的 1.1（尝试号 1→2）')
        again = client.call('claim', run=rs1, node='S1接手', ttl=20)
        c.check('接手领取尝试号递增为 2 且租约截止 26',
                again['attempt'] == 2 and again['lease']['node'] == 'S1接手'
                and again['lease']['deadline'] == 26, again['lease'])
        old2 = client.try_call('submit', run=rs1, shard='1.1', node='S1排空', attempt=1)
        c.check('旧身份向新尝试提交被拒绝（领取身份或期限无效）',
                not old2['ok'] and '领取身份或期限无效' in old2['error'], old2['error'])
        probe_old = client.try_call('lease_check', run=rs1, shard='1.1', node='S1排空', attempt=1)
        probe_new = client.try_call('lease_check', run=rs1, shard='1.1', node='S1接手', attempt=2)
        c.check('旧身份核验无效、新身份核验有效（剩余 20）',
                not probe_old['ok'] and probe_new['ok'] and probe_new['data']['remaining'] == 20,
                (probe_old['error'], probe_new.get('data')))
        report['sections']['S1_cutoff_before_lease'] = {
            'title': '排空截止早于领取到期', 'clock_range': [0, 6],
            'lease_deadline': 10, 'drain_deadline': 6,
            'release_event': ev, 'checks': c.checks}

        # ---- S2：排空截止 12 晚于租约到期 9 ---------------------------------
        c = Checker('S2 截止晚于到期')
        log(6, f'S2：{rs2} 1.1 由 S2排空 领取，ttl=3 → 租约截止 9（早于拟设排空截止 12）')
        s2 = client.call('claim', run=rs2, node='S2排空', ttl=3)
        c.require('租约截止 9', s2['lease']['deadline'] == 9, s2['lease'])
        client.advance_to(7)
        log(7, '请求 S2排空，最晚截止时钟 12')
        d2 = client.call('drain', node='S2排空', deadline=12, note='S2 截止晚于领取到期')
        c.require('场次 D0002 带阻塞且剩余 2 个时钟',
                  d2['id'] == 'D0002' and d2['blockers'][0]['remaining'] == 2, d2['blockers'])

        r = client.advance_to(9)
        log(9, '推进到租约截止 9：普通租期规则先回收，排空截止 12 尚未到达')
        c.require('普通到期回收 1 片', len(r['expired']) == 1
                  and r['expired'][0]['shard'] == '1.1' and r['expired'][0]['attempt'] == 1,
                  r['expired'])
        c.check('排空截止释放为空（不应提前释放）', r['drain_released'] == [], r['drain_released'])
        ov = client.overview()
        ep2 = find_episode(ov, 'D0002')
        c.check('租约消解后排空场次立即收敛，ready_at=9（早于最晚时钟 12）',
                ep2['status'] == 'ready' and ep2['ready_at'] == 9
                and ep2['maintenance_ready'] is True, ep2)
        old = client.try_call('submit', run=rs2, shard='1.1', node='S2排空', attempt=1)
        c.check('过期旧尝试提交被拒绝', not old['ok'] and '分片未在有效领取中' in old['error'], old['error'])

        log(9, 'S2接手 接走 1.1（尝试 2，截止 29）')
        take2 = client.call('claim', run=rs2, node='S2接手', ttl=20)
        c.check('接手成功且尝试号为 2', take2['attempt'] == 2 and take2['lease']['deadline'] == 29,
                take2['lease'])

        r = client.advance_to(12)
        log(12, '推进到排空最晚时钟 12：场次早已收敛，截止不再产生释放')
        c.check('到达更晚的排空截止时无任何排空释放', r['drain_released'] == [], r['drain_released'])
        ov = client.overview()
        ep2 = find_episode(ov, 'D0002')
        c.check('D0002 保持 ready@9，未被 12 改写', ep2['ready_at'] == 9 and ep2['status'] == 'ready', ep2)
        c.check('D0002 释放台账为空（释放来自普通租期到期）', ep2['releases'] == [], ep2['releases'])
        report['sections']['S2_cutoff_after_lease'] = {
            'title': '排空截止晚于领取到期', 'clock_range': [6, 12],
            'lease_deadline': 9, 'drain_deadline': 12,
            'natural_expiry_clock': 9, 'drain_ready_clock': 9,
            'checks': c.checks}

        # ---- S3：有效提交恰好发生在截止前一个逻辑钟 --------------------------
        c = Checker('S3 截止前有效提交')
        log(12, f'S3：{rs3} 1.1 由 S3排空 领取，ttl=4 → 租约截止 16（与排空截止相同）')
        s3 = client.call('claim', run=rs3, node='S3排空', ttl=4)
        c.require('租约截止 16', s3['lease']['deadline'] == 16, s3['lease'])
        client.advance_to(13)
        log(13, '请求 S3排空，最晚截止时钟 16')
        d3 = client.call('drain', node='S3排空', deadline=16, note='S3 截止前一刻提交')
        c.require('场次 D0003', d3['id'] == 'D0003' and d3['blockers'][0]['deadline'] == 16, d3)

        r = client.advance_to(15)
        log(15, '推进到截止前一个逻辑钟 15：租约 16 仍有效，排空截止未到')
        c.check('15 时钟无到期/释放', r['expired'] == [] and r['drain_released'] == [], r)
        ov = client.overview()
        _, sh = find_shard(ov, rs3, '1.1')
        c.check('提交前领取仍为 leased/attempt1/截止16',
                sh['status'] == 'leased' and sh['lease']['attempt'] == 1
                and sh['lease']['deadline'] == 16, sh['lease'])

        log(15, '★ 在时钟 15（恰好截止前 1 个钟）以原身份提交梯度')
        submitted = client.call('submit', run=rs3, shard='1.1', node='S3排空', attempt=1)
        c.check('截止前提交被接受且产出真实梯度结果',
                submitted['status'] == 'done' and submitted['result']['n'] == 2
                and all(isinstance(v, float) for v in submitted['result']['weight']),
                submitted.get('result'))
        ov = client.overview()
        ep3 = find_episode(ov, 'D0003')
        _, sh = find_shard(ov, rs3, '1.1')
        c.check('提交后分片 done，排空场次在 15 即收敛可维护',
                sh['status'] == 'done' and ep3['status'] == 'ready'
                and ep3['ready_at'] == 15 and ep3['blockers'] == [], ep3)

        r = client.advance_to(16)
        log(16, '推进到排空截止 16：阻塞已由正常提交消解，无释放发生')
        c.check('截止时刻无释放（提交优先于强制回收）', r['drain_released'] == []
                and r['expired'] == [], r)

        rej = client.try_call('claim', run=rs3, node='S3排空', ttl=3)
        c.check('即使已 ready，未显式恢复前节点仍不接新片',
                not rej['ok'] and '正在排空（D0003）' in rej['error'], rej['error'])
        report['sections']['S3_submit_just_before_cutoff'] = {
            'title': '有效提交恰好发生在截止前', 'clock_range': [12, 16],
            'lease_deadline': 16, 'drain_deadline': 16, 'submit_clock': 15,
            'checks': c.checks}

        # ---- PAR：其他运行在排空期间完成整轮归约并进入下一轮 ----------------
        c = Checker('PAR 多运行并行')
        log(16, f'并行对照：{rpar}（节点 并行乙） sequential 领取/提交三片并归约')
        for shard_id, ttl in [('1.1', 100), ('1.2', 100), ('1.3', 100)]:
            got = client.call('claim', run=rpar, node='并行乙', ttl=ttl)
            client.call('submit', run=rpar, shard=shard_id, node='并行乙', attempt=got['attempt'])
        committed = client.call('commit', run=rpar)
        c.check('其他运行整轮 5 样本加权归约成功并更新',
                committed['completed'] == 1 and committed['history'][0]['gradient']['n'] == 5
                and committed['round'] == 2 and committed['status'] == 'running',
                {'completed': committed['completed'], 'round': committed['round'],
                 'n': committed['history'][0]['gradient']['n']})
        ov = client.overview()
        run_par = next(r for r in ov['runs'] if r['id'] == rpar)
        c.check('进入第 2 轮并重新切出 3 个待发片',
                run_par['round'] == 2 and run_par['counts'].get('waiting') == 3,
                run_par['counts'])
        report['sections']['PAR_other_run_advances'] = {'checks': c.checks}

        # ---- PAUSE：一般暂停行为保持不变（且暂停仍冻结时钟与排空处理） --------
        c = Checker('PAUSE 暂停行为不变')
        log(16, f'暂停对照：{rpause} 领取后暂停运行，并对其节点设到期 17 的排空')
        ps = client.call('claim', run=rpause, node='暂停节点', ttl=5)
        c.require('暂停对照租约截止 21', ps['lease']['deadline'] == 21, ps['lease'])
        client.call('pause', run=rpause)
        dp = client.call('drain', node='暂停节点', deadline=17)
        c.require('暂停期间仍可登记节点排空场次 D0004', dp['id'] == 'D0004'
                  and dp['blockers'][0]['run'] == rpause, dp)
        rej = client.try_call('advance', steps=1)
        c.check('暂停时推进时钟仍被拒绝且文案不变',
                not rej['ok'] and rej['status'] == 400
                and rej['error'] == '存在暂停运行，逻辑时钟保持不动', rej['error'])
        ov = client.overview()
        c.check('拒绝后逻辑时钟仍为 16（事务回滚）', ov['clock'] == 16, ov['clock'])
        client.call('resume', run=rpause)
        r = client.advance_to(17)
        c.check('恢复后推进到 17：暂停期间被挡住的排空截止按规则释放在途片',
                len(r['drain_released']) == 1 and r['drain_released'][0]['drain'] == 'D0004'
                and r['drain_released'][0]['run'] == rpause
                and r['expired'] == [], r)
        report['sections']['PAUSE_pause_unchanged'] = {'checks': c.checks}

        ov = client.overview()
        report['final_overview'] = {'clock': ov['clock'],
                                    'runs': [{k: r[k] for k in ('id', 'status', 'round', 'completed', 'counts')}
                                             for r in ov['runs']],
                                    'drains': ov['drains'],
                                    'events': ov['events']}
        report['timeline'] = timeline
        all_checks = [ch for sec in report['sections'].values() for ch in sec['checks']]
        report['summary'] = {'total': len(all_checks),
                             'passed': sum(1 for ch in all_checks if ch['passed']),
                             'failed': [ch['name'] for ch in all_checks if not ch['passed']]}
        print(f"\n证据包 A 断言 {report['summary']['passed']}/{report['summary']['total']} 通过")
        return report
    finally:
        client.close()


# ---------------------------------------------------------------------------
# 证据包二：维护取消后重新排空的精确交接（含重启）
# ---------------------------------------------------------------------------

def run_handover(out_dir: Path):
    print('\n' + '=' * 78)
    print('证据包 B：第一次维护取消后重新排空的交接（钟 10/12/13/15，重启，18/24）')
    print('=' * 78)
    db_path = out_dir / 'drain-handover.sqlite3'
    client = Client(db_path)
    report = {'package': 'drain-handover', 'db': str(db_path), 'timeline': [],
              'episodes': {}, 'checks': []}
    timeline = []

    def log(clock, text):
        line = f'[钟 {clock:>3}] {text}'
        print(line)
        timeline.append({'clock': clock, 'text': text})

    def check(name, cond, detail=''):
        ok = Checker('HANDOVER').check(name, cond, detail)
        report['checks'].append({'name': name, 'passed': ok, 'detail': str(detail)})
        return ok

    try:
        _, runs = seed(client,
                       [('值守甲', 3), ('接手乙', 2), ('旁线丙', 3)],
                       {'RA': {'rounds': 2, 'rate': 0.05, 'shard_size': 2},
                        'RB': {'rounds': 1, 'rate': 0.05, 'shard_size': 2},
                        'RC': {'rounds': 2, 'rate': 0.05, 'shard_size': 2}})
        ra, rb, rc = runs['RA'], runs['RB'], runs['RC']

        # 钟 0：值守甲先在 R-A 上完成一片，随后节点空闲（为 10 的排空做准备）。
        log(0, f'准备：值守甲 在 {ra} 领取 1.1（ttl=50）并立即提交，节点恢复空闲')
        pre = client.call('claim', run=ra, node='值守甲', ttl=50)
        client.call('submit', run=ra, shard='1.1', node='值守甲', attempt=pre['attempt'])
        check('准备片已提交', True)

        client.advance_to(10)
        # ---- 第一次维护：钟 10 排空，截止 18 --------------------------------
        log(10, '★ 第一次维护：值守甲 请求排空 D0001，排空最晚时钟 = 18')
        d1 = client.call('drain', node='值守甲', deadline=18, note='第一次维护（随后取消）')
        check('D0001 编号与请求时钟', d1['id'] == 'D0001' and d1['requested_at'] == 10, d1)
        check('D0001 无在途阻塞，请求即收敛可维护',
              d1['status'] == 'ready' and d1['ready_at'] == 10 and d1['maintenance_ready'] is True, d1)

        client.advance_to(12)
        log(12, '★ 维护取消：drain_resume 恢复值守甲 的调度，D0001 记为 resumed，截止 18 作废')
        r1 = client.call('drain_resume', node='值守甲')
        check('D0001 状态 resumed 且恢复时钟为 12',
              r1['status'] == 'resumed' and r1['resumed_at'] == 12 and r1['deadline'] == 18, r1)

        client.advance_to(13)
        # ---- 钟 13：从“另一个运行” R-B 领取一片 -----------------------------
        log(13, f'★ 值守甲 从另一个运行 {rb} 领取 1.1，选择 ttl=12 → 租约截止 25')
        log(13, '  选约理由：25 > 18（第一轮截止经过时仍有效）且 25 > 24'
                '（自然到期不抢先于第二轮排空截止，24 的释放只能来自 D0002 规则）')
        claim2 = client.call('claim', run=rb, node='值守甲', ttl=12)
        lease2 = {'run': rb, 'shard': claim2['id'], 'node': '值守甲',
                  'attempt': claim2['attempt'], 'deadline': claim2['lease']['deadline'],
                  'ttl': 12}
        check('新领取为 R-B/1.1/尝试1/截止25',
              claim2['id'] == '1.1' and claim2['attempt'] == 1
              and claim2['lease'] == {'node': '值守甲', 'deadline': 25, 'attempt': 1}, lease2)

        client.advance_to(15)
        # ---- 钟 15：第二次排空，截止 24 -------------------------------------
        log(15, '★ 第二次维护：值守甲 再次请求排空 D0002，最晚时钟 = 24；'
                '钟 13 的领取成为在途阻塞')
        d2 = client.call('drain', node='值守甲', deadline=24, note='第二次维护（正式排空）')
        check('D0002 请求时钟 15、截止 24、排空中',
              d2['id'] == 'D0002' and d2['requested_at'] == 15 and d2['deadline'] == 24
              and d2['status'] == 'draining', d2)
        check('D0002 阻塞恰为钟 13 的 R-B 领取（剩余 10）',
              len(d2['blockers']) == 1
              and d2['blockers'][0]['run'] == rb and d2['blockers'][0]['shard'] == '1.1'
              and d2['blockers'][0]['attempt'] == 1 and d2['blockers'][0]['deadline'] == 25
              and d2['blockers'][0]['remaining'] == 10, d2['blockers'])
        rej = client.try_call('claim', run=rb, node='值守甲', ttl=3)
        check('第二次排空中拒绝新领取', not rej['ok'] and 'D0002' in rej['error'], rej['error'])

        # ---- 重启：同一数据库文件重新启动服务 -------------------------------
        log(15, '■ 重启服务进程并重新打开同一 SQLite 证据库（不重置状态）')
        db_size = db_path.stat().st_size if db_path.exists() else 0
        client.restart()
        ov = client.overview()
        check('重启后逻辑时钟仍为 15', ov['clock'] == 15, ov['clock'])
        eps = {e['id']: e for e in ov['drains']}
        check('重启后两场排空记录均在',
              set(eps) >= {'D0001', 'D0002'}
              and eps['D0001']['status'] == 'resumed'
              and eps['D0002']['status'] == 'draining',
              {k: (v['status'], v['deadline']) for k, v in eps.items()})
        _, sh = find_shard(ov, rb, '1.1')
        check('重启后钟 13 的领取仍在（leased/值守甲/尝试1/截止25）',
              sh['status'] == 'leased' and sh['lease'] == {'node': '值守甲', 'deadline': 25, 'attempt': 1},
              sh.get('lease'))
        check('证据库文件已持久化（%d 字节）' % db_size, db_size > 0, db_size)

        # ---- 推进到 18：第一轮截止经过 --------------------------------------
        r18 = client.advance_to(18)
        log(18, '★ 推进到 18：D0001 的截止 18 因场次已恢复而作废；'
                'D0002 截止 24 未到；钟 13 租约截止 25 未到期')
        check('钟 18 无普通到期', r18['expired'] == [], r18['expired'])
        check('钟 18 无任何排空释放（旧截止不得误伤第二轮领取）',
              r18['drain_released'] == [], r18['drain_released'])
        ov = client.overview()
        _, sh18 = find_shard(ov, rb, '1.1')
        check('钟 18 第二轮领取仍为有效 leased 身份',
              sh18['status'] == 'leased' and sh18['lease']['deadline'] == 25
              and sh18['lease']['attempt'] == 1, sh18.get('lease'))
        probe18 = client.try_call('lease_check', run=rb, shard='1.1', node='值守甲', attempt=1)
        check('只读核验：钟 18 该领取 valid=true，剩余 7 个时钟',
              probe18['ok'] and probe18['data']['valid'] is True
              and probe18['data']['clock'] == 18 and probe18['data']['remaining'] == 7,
              probe18.get('data') or probe18['error'])
        d1_events = drain_events(ov, drain_id='D0001')
        check('D0001 审计链完整且释放台账为空',
              [e['kind'] for e in d1_events] == ['drain_requested', 'drain_ready', 'drain_resumed']
              and find_episode(ov, 'D0001')['releases'] == [],
              [e['kind'] for e in d1_events])

        # ---- 推进到 24：第二轮截止按 D0002 自己的规则释放 --------------------
        r24 = client.advance_to(24)
        log(24, '★ 推进到 24：租约自然截止 25 仍未到，释放只能由 D0002 的排空截止触发')
        check('钟 24 无普通租期到期（排除自然到期解释）', r24['expired'] == [], r24['expired'])
        check('钟 24 恰好 1 条排空释放', len(r24['drain_released']) == 1, r24['drain_released'])
        rel = r24['drain_released'][0] if r24['drain_released'] else {}
        check('释放事件严格归属 D0002/R-B/1.1/旧尝试1，双截止字段完整',
              rel.get('kind') == 'drain_released' and rel.get('drain') == 'D0002'
              and rel.get('run') == rb and rel.get('shard') == '1.1'
              and rel.get('attempt') == 1 and rel.get('node') == '值守甲'
              and rel.get('lease_deadline') == 25 and rel.get('drain_deadline') == 24
              and rel.get('reason') == 'drain_deadline' and rel.get('clock') == 24, rel)
        ov = client.overview()
        _, sh24 = find_shard(ov, rb, '1.1')
        ep2 = find_episode(ov, 'D0002')
        ep1 = find_episode(ov, 'D0001')
        check('分片回到待发、租约清空', sh24['status'] == 'waiting' and sh24['lease'] is None, sh24)
        check('D0002 收敛 ready@24，值守人员此刻可对值守甲 维护',
              ep2['status'] == 'ready' and ep2['ready_at'] == 24
              and ep2['maintenance_ready'] is True and ep2['blockers'] == [], ep2)
        check('D0002 释放台账记录该次交接',
              len(ep2['releases']) == 1 and ep2['releases'][0]['reason'] == 'drain_deadline'
              and ep2['releases'][0]['released_at'] == 24, ep2['releases'])
        check('D0001 始终保持 resumed、未被 24 影响',
              ep1['status'] == 'resumed' and ep1['releases'] == [] and ep1['resumed_at'] == 12, ep1)

        # ---- 旧持有人的明确结果（释放后、被接走前） --------------------------
        log(24, '旧持有人 值守甲 立即以原身份再提交 → 明确拒绝')
        old_submit_free = client.try_call('submit', run=rb, shard='1.1',
                                          node='值守甲', attempt=1)
        check('释放后旧提交：400「分片未在有效领取中」',
              not old_submit_free['ok'] and old_submit_free['status'] == 400
              and '分片未在有效领取中' in old_submit_free['error'], old_submit_free['error'])
        old_probe_free = client.try_call('lease_check', run=rb, shard='1.1',
                                         node='值守甲', attempt=1)
        check('释放后旧身份核验同样明确无效',
              not old_probe_free['ok'] and '分片未在有效领取中' in old_probe_free['error'],
              old_probe_free['error'])

        # ---- 其他节点接走 ----------------------------------------------------
        log(24, '其他节点 接手乙（容量 2）接走 R-B/1.1，尝试号 1→2，租约截止 32')
        takeover = client.call('claim', run=rb, node='接手乙', ttl=8)
        check('接手领取成功且尝试号为 2',
              takeover['id'] == '1.1' and takeover['attempt'] == 2
              and takeover['lease'] == {'node': '接手乙', 'deadline': 32, 'attempt': 2},
              takeover.get('lease'))

        log(24, '旧持有人在他人新尝试后再次提交 → 明确拒绝（身份/期限不匹配）')
        old_submit_taken = client.try_call('submit', run=rb, shard='1.1',
                                           node='值守甲', attempt=1)
        check('被接走后旧身份提交：400「领取身份或期限无效」',
              not old_submit_taken['ok'] and old_submit_taken['status'] == 400
              and '领取身份或期限无效' in old_submit_taken['error'], old_submit_taken['error'])
        old_probe_taken = client.try_call('lease_check', run=rb, shard='1.1',
                                          node='值守甲', attempt=1)
        check('被接走后旧身份核验：400「领取身份或期限无效」',
              not old_probe_taken['ok'] and '领取身份或期限无效' in old_probe_taken['error'],
              old_probe_taken['error'])

        log(24, '新持有人 接手乙 以尝试 2 正常提交该片（真实梯度，只计一次）')
        taken_submit = client.call('submit', run=rb, shard='1.1', node='接手乙', attempt=2)
        check('接手片提交成功且样本数为 2',
              taken_submit['status'] == 'done' and taken_submit['result']['n'] == 2,
              taken_submit.get('result'))
        stuck = client.try_call('claim', run=rb, node='值守甲', ttl=3)
        check('值守甲 仍处 D0002 排空（ready 未恢复），不能再领新片',
              not stuck['ok'] and 'D0002' in stuck['error'], stuck['error'])

        # ---- 其他运行与节点继续推进 ------------------------------------------
        log(24, f'其他运行继续：{ra} 剩余 1.2/1.3 由 接手乙 完成并归约进入第 2 轮')
        for shard_id in ('1.2', '1.3'):
            got = client.call('claim', run=ra, node='接手乙', ttl=50)
            client.call('submit', run=ra, shard=shard_id, node='接手乙', attempt=got['attempt'])
        commit_a = client.call('commit', run=ra)
        check('R-A 整轮归约完成（n=5）并进入第 2 轮',
              commit_a['completed'] == 1 and commit_a['history'][0]['gradient']['n'] == 5
              and commit_a['round'] == 2,
              {'completed': commit_a['completed'], 'round': commit_a['round']})

        log(24, f'第三个运行 {rc} 由 旁线丙 独立完成整轮归约')
        for shard_id in ('1.1', '1.2', '1.3'):
            got = client.call('claim', run=rc, node='旁线丙', ttl=100)
            client.call('submit', run=rc, shard=shard_id, node='旁线丙', attempt=got['attempt'])
        commit_c = client.call('commit', run=rc)
        check('R-C 在排空交接同期独立推进并完成一轮',
              commit_c['completed'] == 1 and commit_c['history'][0]['gradient']['n'] == 5
              and commit_c['round'] == 2,
              {'completed': commit_c['completed'], 'round': commit_c['round']})

        ov = client.overview()
        # ---- 两次维护各自独立的证据段 ----------------------------------------
        report['episodes']['D0001'] = {
            'title': '第一次维护（请求后取消）',
            'spec': {'requested_clock': 10, 'deadline': 18, 'resumed_clock': 12},
            'final_state': find_episode(ov, 'D0001'),
            'events': drain_events(ov, drain_id='D0001'),
            'clock_18_observation': '截止 18 经过时无释放（场次已于 12 resumed，截止作废）',
        }
        report['episodes']['D0002'] = {
            'title': '第二次维护（正式排空，截止触发交接）',
            'spec': {'requested_clock': 15, 'deadline': 24,
                     'claim_at_clock': 13, 'claim_ttl': 12, 'lease_deadline': 25},
            'final_state': find_episode(ov, 'D0002'),
            'events': drain_events(ov, drain_id='D0002'),
            'clock_18_observation': '钟 18 时钟 13 的领取仍有效（lease_check remaining=7）',
            'clock_24_observation': '钟 24 由 drain_released 按 D0002 规则释放，接手乙 尝试 2 接走',
            'old_holder_results': {
                'after_release_before_takeover': old_submit_free['error'],
                'after_takeover': old_submit_taken['error'],
            },
        }
        report['timeline'] = timeline
        report['final_overview'] = {
            'clock': ov['clock'],
            'runs': [{k: r[k] for k in ('id', 'status', 'round', 'completed', 'counts')}
                     for r in ov['runs']],
            'drains': ov['drains'],
            'events': ov['events'],
        }
        total = len(report['checks'])
        passed = sum(1 for ch in report['checks'] if ch['passed'])
        report['summary'] = {'total': total, 'passed': passed,
                             'failed': [ch['name'] for ch in report['checks'] if not ch['passed']]}
        print(f"\n证据包 B 断言 {passed}/{total} 通过")
        return report
    finally:
        client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='节点排空/恢复场景证据脚本')
    parser.add_argument('--out-dir', default=str(REPO_ROOT / 'evidence'),
                        help='证据 JSON 与 SQLite 库输出目录（默认仓库 evidence/）')
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_a = run_scenarios(out_dir)
    report_b = run_handover(out_dir)

    path_a = out_dir / 'drain-scenarios.json'
    path_b = out_dir / 'drain-handover.json'
    path_a.write_text(json.dumps(report_a, ensure_ascii=False, indent=2, allow_nan=False),
                      encoding='utf-8')
    path_b.write_text(json.dumps(report_b, ensure_ascii=False, indent=2, allow_nan=False),
                      encoding='utf-8')

    # 两次维护场次各自独立的证据文件，便于分别复查。
    episode_files = []
    for eid, ep_evidence in report_b['episodes'].items():
        ep_path = out_dir / f'handover-{eid}.json'
        ep_path.write_text(json.dumps(
            {'package': 'drain-handover', 'episode': eid,
             'database': str(out_dir / 'drain-handover.sqlite3'),
             **ep_evidence}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        episode_files.append(str(ep_path))

    all_failed = report_a['summary']['failed'] + report_b['summary']['failed']
    index = {
        'title': '梯舱节点排空/恢复证据索引',
        'packages': [
            {'id': 'scenarios', 'report': str(path_a),
             'database': str(out_dir / 'drain-scenarios.sqlite3'),
             'passed': report_a['summary']['passed'], 'total': report_a['summary']['total']},
            {'id': 'handover', 'report': str(path_b),
             'database': str(out_dir / 'drain-handover.sqlite3'),
             'passed': report_b['summary']['passed'], 'total': report_b['summary']['total'],
             'episode_evidence': episode_files},
        ],
        'review_commands': [
            'python3 -m examples.drain_walk',
            'BERTH_DB=evidence/drain-handover.sqlite3 BERTH_PORT=8768 python3 -m berth',
            'BERTH_DB=evidence/drain-scenarios.sqlite3 BERTH_PORT=8769 python3 -m berth',
        ],
        'all_passed': not all_failed,
        'failures': all_failed,
    }
    (out_dir / 'drain-evidence-index.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 78)
    print('证据已写入：')
    for p in (path_a, path_b, out_dir / 'drain-evidence-index.json', *map(Path, episode_files)):
        print('  -', p)
    print('可复查数据库：')
    print('  -', out_dir / 'drain-scenarios.sqlite3')
    print('  -', out_dir / 'drain-handover.sqlite3')
    print(f"\n总断言：A {report_a['summary']['passed']}/{report_a['summary']['total']}，"
          f"B {report_b['summary']['passed']}/{report_b['summary']['total']}")
    if all_failed:
        print('失败项：' + '；'.join(all_failed))
        return 1
    print('全部断言通过 ✅')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
