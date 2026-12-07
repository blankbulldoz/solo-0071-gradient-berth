"""可选冗余执行模式的裁决演示与断言。

运行：python3 -m tests.redundancy_scenarios

场景一：两节点、三片，展示等待阈值触发冗余、原领取先返回仍有效、重复返回被拒、
       预算耗尽后回退原租期、租期到期以及轮次切换时预算重置与额外工作量。
场景二：三节点、不同长度慢片，展示多个慢片同时符合条件时优先消弭轮尾拖延、
       冗余副本先返回赢得裁决、主领取到期时存活副本升格、预算阻挡与轮次切换。
"""
from tests.harness import Harness, make_dataset, make_nodes, submit_lease
from berth.leases import leases_of


def log(title):
    print('\n' + '=' * 72)
    print(title)
    print('=' * 72)


def snapshot(h, run_key):
    run = h.run(run_key)
    print(f'时钟={h.clock}  轮次={run["round"]}  冗余预算={run.get("spare_budget")}  '
          f'已耗={run.get("spare_spent", 0)}')
    for s in run['shards']:
        leases = leases_of(s)
        who = '无' if not leases else '；'.join(
            f'{item["node"]}(尝试{item["attempt"]},{item["role"]},截止{item["deadline"]})'
            for item in leases)
        print(f'  片 {s["id"]} 行数={len(s["rows"])} 状态={s["status"]} 在途={who} 结果={s["result"] is not None}')


def scenario_two_nodes_three_shards():
    log('场景一：两节点 · 三片 · 等待阈值=2 · 每轮冗余样本行预算=2')
    h = Harness()
    data = make_dataset(h, train_rows=5, holdout_rows=2)
    make_nodes(h, [('青', 3), ('岚', 3)])
    run = h.call('run', dataset=data['id'], rounds=2, rate=0.05, shard_size=2,
                 redundant=True, wait_threshold=2, spare_budget=2)
    key = run['id']
    print('三片行数：', [len(s['rows']) for s in run['shards']], '（2、2、1）')

    log('步骤1 t=0：两节点各领一片；第三片待发')
    a = h.call('claim', run=key, node='青', ttl=6)
    b = h.call('claim', run=key, node='岚', ttl=6)
    assert a['id'] == '1.1' and b['id'] == '1.2'
    snapshot(h, key)

    log('步骤2 t=0：节点都忙，冗余领取被拒（容量与预算尚未进入判断）')
    msg = h.reject('claim', run=key, node='青', ttl=3)
    print('  拒绝：', msg)
    assert msg == '节点已有在途分片'

    h.call('advance', steps=1)  # t=1
    log('步骤3 t=1：岚提交 1.2 后变空闲；1.3 待发，空闲节点优先领取待发片而非开冗余')
    submit_lease(h, key, b['id'], b['lease'])
    c = h.call('claim', run=key, node='岚', ttl=6)
    assert c['id'] == '1.3'
    print('  岚领取待发片 1.3；此时 1.1 仅等待 1 拍，未达阈值，且两节点再忙')
    assert h.reject('claim', run=key, node='岚', ttl=3) == '节点已有在途分片'
    assert not h.events('replicated', key)

    h.call('advance', steps=1)  # t=2
    log('步骤4 t=2：1.1 已等待 2 拍达到阈值；岚忙于 1.3，暂无空闲节点承接冗余')
    assert h.reject('claim', run=key, node='岚', ttl=3) == '节点已有在途分片'
    print('  无空闲节点，慢片 1.1 继续等待，未产生冗余事件')

    log('步骤5 t=2：岚提交 1.3 后空闲，立刻对慢片 1.1 发起冗余副本（2 行，预算 2→0）')
    submit_lease(h, key, c['id'], c['lease'])
    backup = h.call('claim', run=key, node='岚', ttl=3)
    assert backup['id'] == '1.1'
    backup_attempt = h.shard(key, '1.1')['backups'][0]['attempt']
    slow = h.shard(key, '1.1')
    assert len(slow['backups']) == 1 and slow['backups'][0]['node'] == '岚'
    assert h.run(key)['spare_spent'] == 2
    event = h.events('replicated', key)[-1]
    assert event['waited'] == 2 and event['rows'] == 2 and event['spare_left'] == 0
    print('  冗余事件：', event)
    snapshot(h, key)

    h.call('advance', steps=1)  # t=3
    log('步骤6 t=3：原领取（青）先返回，赢得裁决；岚的副本失效、节点重新空闲')
    submit_lease(h, key, a['id'], a['lease'])
    slow = h.shard(key, '1.1')
    assert slow['status'] == 'done' and slow['lease'] is None and slow['backups'] == []
    verdict = h.events('adjudicated', key)[-1]
    assert verdict['winner'] == '青' and verdict['losers'] == ['岚'] and verdict['role'] == 'primary'
    print('  裁决事件：', verdict)
    snapshot(h, key)

    log('步骤7 t=3：岚再交同片结果属重复返回，被拒（同一轮同片只计一次）')
    msg = h.reject('submit', run=key, shard='1.1', node='岚', attempt=backup_attempt)
    print('  拒绝：', msg)
    assert '分片未在有效领取中' in msg

    log('步骤8 t=3：本轮片全部完成，预算已耗 2/2；无活可领，原派发路径照常应答')
    assert h.run(key)['spare_spent'] == h.run(key)['spare_budget'] == 2
    msg = h.reject('claim', run=key, node='岚', ttl=3)
    print('  拒绝：', msg)
    assert msg == '没有适合该节点的待发分片'

    log('步骤9：三片齐备，归约第 1 轮；每片恰好一个结果，额外计算 2 样本行')
    committed = h.call('commit', run=key)
    assert committed['completed'] == 1
    assert committed['history'][0]['gradient']['n'] == 5
    print('  归约样本 n =', committed['history'][0]['gradient']['n'],
          '（冗余副本未进入归约）；第1轮额外工作量 = 2 样本行')

    log('步骤10 轮次切换：新轮分片重置，冗余预算恢复 2，已耗清零')
    assert h.run(key)['spare_budget'] == 2 and h.run(key)['spare_spent'] == 0
    assert all(s['status'] == 'waiting' and s['backups'] == [] for s in h.run(key)['shards'])
    snapshot(h, key)

    log('步骤11 新轮 t=3：租期到期仍按原逻辑回收，过期身份不能交回')
    d = h.call('claim', run=key, node='青', ttl=2)
    h.call('advance', steps=2)  # t=5
    expired = h.events('expired', key)
    assert any(e['shard'] == d['id'] and e['attempt'] == 1 for e in expired)
    again = h.call('claim', run=key, node='青', ttl=3)
    assert again['id'] == d['id'] and again['attempt'] == 2
    msg = h.reject('submit', run=key, shard=d['id'], node='青', attempt=1)
    print('  过期提交拒绝：', msg)
    assert '领取身份或期限无效' in msg
    submit_lease(h, key, again['id'], again['lease'])
    for shard in h.run(key)['shards']:
        if shard['status'] == 'waiting':
            lease = h.call('claim', run=key, node='岚', ttl=5)
            assert lease['id'] == shard['id']
            submit_lease(h, key, shard['id'], lease['lease'])
    h.call('commit', run=key)
    assert h.run(key)['status'] == 'complete'
    print('  非冗余路径（到期→重派→提交→归约）行为与基线一致。')


def scenario_three_nodes_mixed_lengths():
    log('场景二：三节点 · 三片(3/3/1 不同长度) · 等待阈值=2 · 每轮冗余预算=3')
    h = Harness()
    data = make_dataset(h, train_rows=7, holdout_rows=2)
    make_nodes(h, [('甲', 3), ('乙', 3), ('丙', 3)])
    run = h.call('run', dataset=data['id'], rounds=2, rate=0.05, shard_size=3,
                 redundant=True, wait_threshold=2, spare_budget=3)
    key = run['id']
    print('三片行数：', [len(s['rows']) for s in run['shards']], '（3、3、1，长度不同）')

    log('步骤1 t=0：三节点各领一片，全部在途，无待发片；之后空闲节点只能考虑冗余')
    a = h.call('claim', run=key, node='甲', ttl=3)   # 1.1 慢片，截止 3
    b = h.call('claim', run=key, node='乙', ttl=8)   # 1.2
    c = h.call('claim', run=key, node='丙', ttl=8)   # 1.3（1 行）
    assert [a['id'], b['id'], c['id']] == ['1.1', '1.2', '1.3']
    b_attempt = b['attempt']
    snapshot(h, key)

    h.call('advance', steps=2)  # t=2
    log('步骤2 t=2：各片等待 2 拍达阈值；三节点仍忙，暂无承接冗余的空闲节点')
    assert h.reject('claim', run=key, node='甲', ttl=3) == '节点已有在途分片'
    assert not h.events('replicated', key)

    h.call('advance', steps=1)  # t=3
    log('步骤3 t=3：1.1 主领取（甲，截止3）到期回归待发；1.2、1.3 仍在途')
    expired_now = [e for e in h.events('expired', key) if e['clock'] == 3]
    assert [e['shard'] for e in expired_now] == ['1.1']
    print('  到期事件：', [e['shard'] for e in expired_now])

    log('步骤4 t=3：甲重新领取待发片 1.1（尝试 2）；待发片优先于冗余，尚无冗余事件')
    a2 = h.call('claim', run=key, node='甲', ttl=8)
    assert a2['id'] == '1.1' and a2['attempt'] == 2
    assert not h.events('replicated', key)

    h.call('advance', steps=1)  # t=4
    log('步骤5 t=4：丙提交小片 1.3 后空闲；1.2 与 1.1 同时符合阈值，按等待时长→分片号选 1.2')
    submit_lease(h, key, c['id'], c['lease'])
    backup_b = h.call('claim', run=key, node='丙', ttl=4)
    assert backup_b['id'] == '1.2'
    event = h.events('replicated', key)[-1]
    assert event['shard'] == '1.2' and event['rows'] == 3 and event['spare_left'] == 0
    print('  冗余事件（优先 1.2）：', event)
    snapshot(h, key)

    log('步骤6 t=4：预算 3 已耗尽；丙持副本在途不可再领（节点单领取约束）')
    assert h.run(key)['spare_spent'] == 3
    assert h.reject('claim', run=key, node='丙', ttl=3) == '节点已有在途分片'

    h.call('advance', steps=1)  # t=5
    log('步骤7 t=5：1.2 的冗余副本（丙）先于原领取（乙）返回，副本赢得裁决')
    submit_lease(h, key, '1.2', h.shard(key, '1.2')['backups'][0])
    verdict = h.events('adjudicated', key)[-1]
    assert verdict['winner'] == '丙' and verdict['losers'] == ['乙'] and verdict['role'] == 'backup'
    print('  裁决事件：', verdict)
    s12 = h.shard(key, '1.2')
    assert s12['status'] == 'done' and s12['backups'] == []

    log('步骤8 t=5：原领取乙的重复返回被拒；乙已因裁决重新空闲')
    msg = h.reject('submit', run=key, shard='1.2', node='乙', attempt=b_attempt)
    print('  拒绝：', msg)
    assert '分片未在有效领取中' in msg

    log('步骤9 t=5：乙空闲，1.1 仍符合阈值且无副本；但预算已耗尽 → 预算阻挡，原租期继续')
    msg = h.reject('claim', run=key, node='乙', ttl=3)
    print('  拒绝：', msg)
    assert msg == '冗余样本预算不足，等待原租期处理'

    h.call('advance', steps=1)  # t=6
    log('步骤10 t=6：1.1 始终未获得冗余，原领取甲正常提交，回退原租期逻辑')
    submit_lease(h, key, a2['id'], a2['lease'])
    assert h.shard(key, '1.1')['status'] == 'done'

    log('步骤11：三片齐备归约，每片恰好一个结果；第 1 轮额外工作量 = 3 样本行（预算用尽）')
    assert h.run(key)['spare_spent'] == 3   # 归约前确认第 1 轮预算已用尽
    round_one_extra = sum(e['rows'] for e in h.events('replicated', key))
    assert round_one_extra == 3
    committed = h.call('commit', run=key)
    assert committed['history'][0]['gradient']['n'] == 7
    print('  归约 n =', committed['history'][0]['gradient']['n'], '；第1轮额外工作量 = 3 样本行')

    log('步骤12 轮次切换：预算重置为 3、已耗清零；旧轮分片身份不能再交回')
    assert h.run(key)['spare_spent'] == 0 and h.run(key)['spare_budget'] == 3
    msg = h.reject('submit', run=key, shard='1.1', node='甲', attempt=2)
    print('  旧轮提交拒绝：', msg)
    assert '分片未在有效领取中' in msg

    log('步骤13 新轮 t=6：甲领 2.1 慢片，等待达阈值后乙加冗余；甲主领取到期，存活副本升格')
    p = h.call('claim', run=key, node='甲', ttl=3)    # 2.1 截止 9
    assert p['id'] == '2.1'
    p_attempt = p['attempt']
    h.call('claim', run=key, node='乙', ttl=8)        # 2.2
    h.call('claim', run=key, node='丙', ttl=8)        # 2.3
    h.call('advance', steps=2)  # t=8，2.1 等待 2 拍达阈值
    submit_lease(h, key, '2.3', h.shard(key, '2.3')['lease'])  # 丙变空闲
    backup = h.call('claim', run=key, node='丙', ttl=8)        # 3 行，预算 3→0
    assert backup['id'] == '2.1' and h.run(key)['spare_spent'] == 3
    h.call('advance', steps=1)  # t=9，甲的主领取截止 9 到期
    promoted = h.events('promoted', key)[-1]
    assert promoted['node'] == '丙' and promoted['shard'] == '2.1'
    s21 = h.shard(key, '2.1')
    assert s21['lease']['node'] == '丙' and s21['backups'] == []
    print('  升格事件：', promoted)
    snapshot(h, key)

    log('步骤14：甲的过期主领取提交被拒；升格后的丙提交成为该片唯一有效结果')
    msg = h.reject('submit', run=key, shard='2.1', node='甲', attempt=p_attempt)
    print('  过期主领取拒绝：', msg)
    assert '领取身份或期限无效' in msg
    submit_lease(h, key, '2.1', s21['lease'])
    assert h.shard(key, '2.1')['status'] == 'done'

    log('步骤15：完成剩余在途片 2.2 并归约，运行结束；核对两轮额外工作量')
    submit_lease(h, key, '2.2', h.shard(key, '2.2')['lease'])
    h.call('commit', run=key)
    assert h.run(key)['status'] == 'complete'
    replicated = h.events('replicated', key)
    extra = sum(e['rows'] for e in replicated)
    print(f'  两轮各发起冗余 1 次，额外计算样本行合计 = {extra}（第1轮 3 + 第2轮 3）')
    assert extra == 6


def main():
    scenario_two_nodes_three_shards()
    scenario_three_nodes_mixed_lengths()
    log('全部冗余裁决断言通过')
    print('已覆盖：阈值触发、主/副本先后返回、重复返回拒绝、租期到期、副本升格、'
          '多慢片优先级、预算耗尽阻挡、轮次切换预算重置与额外工作量。\n')


if __name__ == '__main__':
    main()
