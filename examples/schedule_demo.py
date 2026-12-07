"""轮次分片规划验证：容量 2/5/8 三节点（最快节点固定开销更大），训练行 7 与 23。

通过真实 HTTP 入口走完 schedule -> planned_run -> claim -> submit -> commit，
并以同样的领取/时钟规则模拟原固定片长计划，比较单轮完成时间与节点分工。
"""
import tempfile, threading, urllib.request, urllib.error, json
from pathlib import Path
from berth.server import server

# 节点画像：容量 2/5/8；每行耗时 3/2/1（容量 8 的节点最快），
# 但最快节点固定开销 5 最大，小节点开销依次为 2、3。
TIMING = {'乙': {'overhead': 2, 'per_row': 3},
          '甲': {'overhead': 3, 'per_row': 2},
          '丙': {'overhead': 5, 'per_row': 1}}
NODE_ORDER = ['乙', '甲', '丙']
CAPACITY = {'乙': 2, '甲': 5, '丙': 8}
TTL = 1000


def profile_payload():
    return [{'node': n, 'overhead': TIMING[n]['overhead'], 'per_row': TIMING[n]['per_row']} for n in NODE_ORDER]


def shard_duration(node, rows):
    return TIMING[node]['overhead'] + TIMING[node]['per_row'] * rows


def main():
    with tempfile.TemporaryDirectory() as folder:
        service = server(str(Path(folder) / 'schedule-demo.sqlite3'), 0)
        t = threading.Thread(target=service.serve_forever, daemon=True)
        t.start()
        base = f'http://127.0.0.1:{service.server_port}/api/berth/'

        def call(action, **payload):
            if action == 'overview':
                req = urllib.request.Request(base + 'overview')
            else:
                req = urllib.request.Request(base + action, data=json.dumps(payload).encode(),
                                             headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req) as response:
                return json.load(response)

        def reject(action, **payload):
            try:
                call(action, **payload)
            except urllib.error.HTTPError as exc:
                assert exc.code == 400
                return json.load(exc)
            raise RuntimeError('期待领域约束拒绝')

        report = {'节点': [{'node': n, 'capacity': CAPACITY[n], **TIMING[n]} for n in NODE_ORDER], '数据集': []}
        try:
            for name in NODE_ORDER:
                call('node', name=name, capacity=CAPACITY[name])

            datasets = {}
            for train_n in (7, 23):
                rows = [{'id': f't{i}', 'split': 'train', 'x': [float(i), 1.0], 'y': float(i % 5)}
                        for i in range(train_n)]
                rows += [{'id': f'h{i}', 'split': 'holdout', 'x': [float(i), 0.0], 'y': 1.0} for i in range(2)]
                datasets[train_n] = call('dataset', features=['a', 'b'], rows=rows)

            def drive_round(run_id, round_no):
                """按服务真实领取/提交规则推进一个轮次，返回完成时钟与节点分工。"""
                overview = call('overview')
                run = next(r for r in overview['runs'] if r['id'] == run_id)
                shards = run['shards']
                train_rows = sum(len(s['rows']) for s in shards)
                # 覆盖恰好一次：分片行集合互不相交且总数等于训练行数
                flat = [row for s in shards for row in s['rows']]
                assert len(flat) == train_rows and len(set(flat)) == train_rows
                for s in shards:
                    if s.get('node'):
                        assert len(s['rows']) <= CAPACITY[s['node']]

                clock = 0
                service_clock = 0
                free_at = {n: 0 for n in NODE_ORDER}
                active = {}          # node -> (shard, finish_clock)
                node_work = {n: [] for n in NODE_ORDER}
                done = set()

                def try_claim(node):
                    try:
                        return call('claim', run=run_id, node=node, ttl=TTL)
                    except urllib.error.HTTPError as exc:
                        assert exc.code == 400
                        return None

                while len(done) < len(shards):
                    for node in NODE_ORDER:
                        if node in active or free_at[node] > clock:
                            continue
                        shard = try_claim(node)
                        if shard is not None:
                            # 规划分片只能被其归属节点取走
                            if shard.get('node'):
                                assert shard['node'] == node
                            assert shard['lease']['deadline'] > service_clock
                            finish = clock + shard_duration(node, len(shard['rows']))
                            active[node] = (shard, finish)
                            node_work[node].append({'shard': shard['id'], 'rows': len(shard['rows']),
                                                    'start': clock, 'finish': finish})
                    if not active:
                        raise RuntimeError('出现无人可领取的待发分片，计划无法走完')
                    next_clock = min(finish for _, finish in active.values())
                    steps = next_clock - service_clock
                    if steps > 0:
                        call('advance', steps=steps)
                        service_clock += steps
                    clock = next_clock
                    finished = [n for n, (_, finish) in active.items() if finish <= clock]
                    for node in finished:
                        shard, _ = active.pop(node)
                        call('submit', run=run_id, node=node, shard=shard['id'], attempt=shard['attempt'])
                        done.add(shard['id'])
                        free_at[node] = clock
                committed = call('commit', run=run_id)
                # 节点工作不重叠：同一节点各片时间区间首尾相接、无交叠
                for node, pieces in node_work.items():
                    for earlier, later in zip(pieces, pieces[1:]):
                        assert later['start'] >= earlier['finish']
                return clock, node_work, committed

            for train_n in (7, 23):
                data_id = datasets[train_n]['id']
                section = {'训练行数': train_n, '规划': [], '固定片长': []}

                # 1) 时限不足：必须返回证据与最早可交付方案，而非空计划
                tight = 6 if train_n == 7 else 15
                miss = call('schedule', dataset=data_id, nodes=profile_payload(), deadline=tight)
                assert miss['feasible'] is False and len(miss['shards']) > 0
                assert miss['evidence']['deadline_capacity'] < train_n
                assert miss['eta'] > tight

                # 2) 可行时限下规划（恰好取最早完成时间，验证边界）
                ok_deadline = 8 if train_n == 7 else 21
                plan = call('schedule', dataset=data_id, nodes=profile_payload(), deadline=ok_deadline)
                assert plan['feasible'] is True and plan['eta'] <= ok_deadline
                covered = sorted(row for s in plan['shards'] for row in s['rows'])
                expected = sorted(r['id'] for r in datasets[train_n]['rows'] if r['split'] == 'train')
                assert covered == expected
                for s in plan['shards']:
                    assert len(s['rows']) <= CAPACITY[s['node']]

                section['规划'].append({
                    '时限': tight, '可满足': miss['feasible'], '预计完成': miss['eta'],
                    '时限内可交付行数': miss['evidence']['deadline_capacity'],
                    '各节点时限内上限': miss['evidence']['per_node_at_deadline'],
                    '最早方案分片': [{'分片': s['id'], '节点': s['node'], '行数': len(s['rows']),
                                  '耗时': s['duration']} for s in miss['shards']]})
                section['规划'].append({
                    '时限': ok_deadline, '可满足': plan['feasible'], '预计完成': plan['eta'],
                    '分片': [{'分片': s['id'], '节点': s['node'], '行数': len(s['rows']),
                              '耗时': s['duration']} for s in plan['shards']]})

                # 3) 规划交给现有领取/归约过程真正走完（两轮）
                run = call('planned_run', schedule=plan['id'], rounds=2, rate=0.03)
                first_clock, first_work, after_first = drive_round(run['id'], 1)
                second_clock, second_work, after_second = drive_round(run['id'], 2)
                assert after_second['status'] == 'complete'
                assert first_clock == plan['eta'] and second_clock == plan['eta']
                # 规划归属必须被执行过程遵守
                overview = call('overview')
                live = next(r for r in overview['runs'] if r['id'] == run['id'])
                section['执行验证'] = {
                    '轮次数': 2, '首轮完成时钟': first_clock, '次轮完成时钟': second_clock,
                    '节点分工': {n: [{'分片': w['shard'], '行数': w['rows']} for w in first_work[n]] for n in NODE_ORDER},
                    '归约样本数': after_first['history'][0]['gradient']['n'],
                    '终态': live['status']}
                assert after_first['history'][0]['gradient']['n'] == train_n

                # 4) 原固定片长行为保持可用，并做对比（每个规模两种片长）
                for size in (5, 2):
                    fixed_run = call('run', dataset=data_id, rounds=1, rate=0.03, shard_size=size)
                    clock, work, committed = drive_round(fixed_run['id'], 1)
                    idle = [n for n, pieces in work.items() if not pieces]
                    section['固定片长'].append({
                        '片长': size, '完成时钟': clock,
                        '空闲节点': idle,
                        '节点领片数': {n: len(work[n]) for n in NODE_ORDER},
                        '节点总行数': {n: sum(w['rows'] for w in work[n]) for n in NODE_ORDER}})
                report['数据集'].append(section)

            # 规划运行也必须能在轮次边界保存制品并恢复
            plan_run = call('planned_run', schedule=call('schedule',
                            dataset=datasets[7]['id'], nodes=profile_payload(), deadline=8)['id'],
                            rounds=2, rate=0.03)
            drive_round(plan_run['id'], 1)
            artifact = call('artifact', run=plan_run['id'])
            restored = call('restore', artifact=artifact['id'], rounds=3)
            assert restored['plan']['schedule'] == plan_run['plan']['schedule']
            # 走完第二轮后运行完成，领取必须被拒绝；原固定片长运行仍可正常建立
            drive_round(plan_run['id'], 2)
            reject('claim', run=plan_run['id'], node='丙', ttl=10)
            assert call('run', dataset=datasets[7]['id'], rounds=1, rate=0.03, shard_size=2)['id']
            report['制品恢复'] = {'artifact': artifact['id'], 'restored': restored['id']}

            print(json.dumps(report, ensure_ascii=False, indent=2))
            lines = ['', '== 单轮完成时间与节点分工对比 ==']
            for section in report['数据集']:
                n = section['训练行数']
                eta = section['规划'][1]['预计完成']
                lines.append(f'训练行 {n}：规划最早完成 T*={eta}（可行时限 {section["规划"][1]["时限"]}）；'
                             f'时限 {section["规划"][0]["时限"]} 不可行，时限内仅能交付 '
                             f'{section["规划"][0]["时限内可交付行数"]}/{n} 行，最早方案仍已返回')
                for fixed in section['固定片长']:
                    idle = '、'.join(fixed['空闲节点']) or '无'
                    lines.append(f'  固定片长 {fixed["片长"]}：完成时钟 {fixed["完成时钟"]}，'
                                 f'空闲节点 {idle}，节点领片 {fixed["节点领片数"]}')
            print('\n'.join(lines))
        finally:
            service.shutdown()
            service.server_close()
            t.join()


if __name__ == '__main__':
    main()
