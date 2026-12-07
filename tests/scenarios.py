"""回归场景：合法输入矩阵 + 生命周期/身份交错场景。

覆盖轴（对应用户需求）：

* 不同片长：``shard_size ∈ {1,2,3,4,5}``，训练行 5/6/7/8，尾片长度
  含 1 行、2 行、3 行等非均匀形态；
* 领取顺序：顺序领取、多节点预领后按任意排列提交、节点容量过滤把领取
  顺序改写为“尾片优先”；
* 租期重派：短 TTL → 时钟推进过期 → 旧尝试提交被拒 → 同片 attempt+1
  重领 → 新尝试提交；
* 数值相消：大尺度正负成对项在归约中相消，以及单行尾片携带大项只能靠
  样本数加权正确折叠；
* 暂停继续、轮次边界制品、恢复建立新运行、SQLite 重启续跑、新旧运行
  交错时的节点占用、身份与全局事件序列。

所有场景都走真实 HTTP（``tests.client.Harness`` 启动完整 berth 服务），
数值判定由 :mod:`tests.oracle` 的独立不分片参考给出。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import oracle, verify
from .client import Client, Harness
from .verify import (
    CLASS_FLOW,
    CLASS_IDENTITY,
    CLASS_NUMERIC,
    Finding,
    Report,
    assert_rejected,
    audit_event_stream,
    find_run,
    holdout_rows,
    train_rows,
    verify_committed_round,
    verify_decimal_chain,
    within,
)


# ---------------------------------------------------------------------------
# 输入数据集（全部满足 berth.datasets 的登记契约：身份互异、两分区非空、
# 特征 1..20、元素与目标 |v|<=1e6）
# ---------------------------------------------------------------------------

def _row(rid: str, split: str, x: list[float], y: float) -> dict[str, Any]:
    return {"id": rid, "split": split, "x": x, "y": y}


def ds_linear8() -> dict[str, Any]:
    """2 特征、8 训练 + 3 留出，温和尺度的确定性数据（片长扫描主力）。"""
    rows = []
    for i in range(8):
        x0 = round((i - 3.5) * 0.5, 6)          # -1.75 .. 1.75
        x1 = round((i % 3 - 1) * 0.75 + 0.25, 6)
        y = round(1.1 * x0 - 0.6 * x1 + 0.4 + 0.03 * i, 6)
        rows.append(_row(f"l{i:02d}", "train", [x0, x1], y))
    for j, i in enumerate((1, 4, 6)):
        x0 = round((i - 3.5) * 0.5, 6)
        x1 = round((i % 3 - 1) * 0.75 + 0.25, 6)
        y = round(1.1 * x0 - 0.6 * x1 + 0.4 + 0.03 * i, 6)
        rows.append(_row(f"lh{j}", "holdout", [x0, x1], y))
    return {"key": "linear8", "features": ["alpha", "beta"], "rows": rows}


def ds_canonical5() -> dict[str, Any]:
    """项目 canonical 形态：5 训练行按 size=2 拆为 2、2、1；2 留出。

    数值与 ``examples.walk`` 同源风格（``i/3``、``i/4+1``），宽度 1 便于
    手算复核偏置梯度。
    """
    rows = []
    for i in range(7):
        rows.append(_row(
            f"c{i}", "train" if i < 5 else "holdout",
            [i / 3.0], i / 4.0 + 1.0,
        ))
    return {"key": "canonical5", "features": ["响应"], "rows": rows}


def _cancel_pair_rows(prefix: str) -> list[dict[str, Any]]:
    """三对大尺度正负对称样本；初始权重下 x 坐标全轮贡献精确相消。"""
    specs = [
        (1000.0, 0.75), (-1000.0, 0.75),
        (1000.0, -1.25), (-1000.0, -1.25),
        (250.0, 3.0), (-250.0, 3.0),
    ]
    return [
        _row(f"{prefix}{i}", "train", [x], y)
        for i, (x, y) in enumerate(specs)
    ]


def ds_cancel_pairs6() -> dict[str, Any]:
    """数值相消：6 训练行、size=3 → [3,3]，两片大梯度在重组时相消为 0。"""
    rows = _cancel_pair_rows("k")
    rows += [
        _row("kh0", "holdout", [10.0], 0.5),
        _row("kh1", "holdout", [-10.0], 0.5),
    ]
    return {"key": "cancel-pairs6", "features": ["scale"], "rows": rows}


def ds_cancel_tail7() -> dict[str, Any]:
    """相消 + 单行尾片：7 训练行、size=3 → [3,3,1]。

    前 6 行 x·y 之和为 0；第 7 行 (x=400, y=-5) 携带 -2000 的 x·y 项，
    尾片自身梯度极大，只有按样本数加权才能正确折叠进全轮均值；等片权
    平均会产生 ~7.6e2 的梯度偏差。
    """
    rows = _cancel_pair_rows("k")
    rows.append(_row("k6", "train", [400.0], -5.0))
    rows += [
        _row("th0", "holdout", [400.0], -5.0),
        _row("th1", "holdout", [12.0], 0.25),
    ]
    return {"key": "cancel-tail7", "features": ["scale"], "rows": rows}


def ds_capacity7() -> dict[str, Any]:
    """容量顺序用：7 训练行、size=3 → 固定片长切分 [3,3,1]，宽度 2。

    末片恰好 1 行；容量 1 的节点只能领取末片，从而把“首个领取”从
    片序头片改写为尾片，用于覆盖节点容量改变领取顺序的合法输入。
    """
    x0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    x1 = [0.5, -0.5, 1.5, -1.5, 0.25, -0.25, 2.0]
    rows = [
        _row(f"q{i}", "train", [x0[i], x1[i]],
             round(0.8 * x0[i] - 0.3 * x1[i] + 0.1 * (i % 2), 6))
        for i in range(7)
    ]
    rows += [
        _row("qh0", "holdout", [3.0, 0.5], 2.6),
        _row("qh1", "holdout", [6.0, -0.25], 4.9),
    ]
    return {"key": "capacity7", "features": ["load", "offset"], "rows": rows}


DATASETS: dict[str, Callable[[], dict[str, Any]]] = {
    "linear8": ds_linear8,
    "canonical5": ds_canonical5,
    "cancel-pairs6": ds_cancel_pairs6,
    "cancel-tail7": ds_cancel_tail7,
    "capacity7": ds_capacity7,
}


@dataclass
class Case:
    name: str
    dataset: Callable[[], dict[str, Any]]
    shard_size: int
    rounds: int = 3
    rate: float = 0.05
    strategy: str = "sequential"   # sequential | permuted | capacity | redispatch
    nodes: list[tuple[str, int]] = field(default_factory=lambda: [("n1", 1000)])
    permutation: list[int] | None = None

    def dataset_spec(self) -> dict[str, Any]:
        return self.dataset()


# 矩阵定义：片长 / 顺序 / 重派 / 相消 / 尾片 / 容量的交叉覆盖
def matrix_cases() -> list[Case]:
    cases = [
        # D1 片长扫描：1（每片一行）、2、3（非均匀 3,3,2）、5（5,3）
        Case("linear8-shard1-seq", ds_linear8, 1, rounds=3, rate=0.05),
        Case("linear8-shard2-seq", ds_linear8, 2, rounds=3, rate=0.05),
        Case("linear8-shard3-seq", ds_linear8, 3, rounds=3, rate=0.05),
        Case("linear8-shard5-seq", ds_linear8, 5, rounds=3, rate=0.05),
        # canonical 5 → 2,2,1：顺序与乱序完成
        Case("canonical5-shard2-seq", ds_canonical5, 2, rounds=4, rate=0.05),
        Case("canonical5-shard2-perm", ds_canonical5, 2, rounds=3, rate=0.05,
             strategy="permuted", nodes=[("pa", 1000), ("pb", 1000), ("pc", 1000)],
             permutation=[2, 0, 1]),
        # 数值相消 + 乱序提交（两片反向完成）。学习率取 1e-6：数据尺度达
        # 1e3，反馈系数 η·2·Σx²/N 约 1.4，保证 3 轮内权重不发散，使容差
        # 标定聚焦“归约分组舍入”而非优化动力学放大。
        Case("cancel6-shard3-perm", ds_cancel_pairs6, 3, rounds=3, rate=1e-6,
             strategy="permuted", nodes=[("pa", 1000), ("pb", 1000)],
             permutation=[1, 0]),
        # 数值相消 + 租期重派（第 2 轮过期/旧尝试拒绝/attempt+1）
        Case("cancel6-shard3-redispatch", ds_cancel_pairs6, 3, rounds=3, rate=1e-6,
             strategy="redispatch"),
        # 单行尾片 + 大尺度相消项，加权归约正确性
        Case("cancel-tail7-shard3-seq", ds_cancel_tail7, 3, rounds=3, rate=1e-6),
        # 节点容量改写领取顺序：几何 [3,3,1] 被 cap1/3/3 节点以
        # 尾片(1) → 头片(3) → 中片(3) 的顺序领取，完成顺序再打乱
        Case("capacity7-capacity-order", ds_capacity7, 3, rounds=3, rate=0.05,
             strategy="capacity",
             nodes=[("small", 1), ("mid", 3), ("big", 3)]),
    ]
    return cases


# ---------------------------------------------------------------------------
# 低层动作驱动
# ---------------------------------------------------------------------------

def register_dataset(client: Client, spec: dict[str, Any]) -> str:
    ds = client.call("dataset", features=spec["features"], rows=spec["rows"])
    return ds["id"]


def register_nodes(client: Client, nodes: list[tuple[str, int]]) -> None:
    for name, capacity in nodes:
        client.call("node", name=name, capacity=capacity)


def submit_claim(client: Client, run_id: str, claim: dict[str, Any]) -> dict[str, Any]:
    lease = claim["lease"]
    return client.call(
        "submit",
        run=run_id,
        node=lease["node"],
        shard=claim["id"],
        attempt=claim["attempt"],
    )


def drive_sequential_round(
    client: Client, rep: Report, scenario: str, run_id: str,
    node: str, round_no: int, ttl: int = 100,
) -> dict[str, Any]:
    """按分片计划顺序，逐片领取→提交（单节点，领取即完成），最后提交屏障。"""
    overview = client.overview()
    run = find_run(overview, run_id)
    for shard in run["shards"]:
        if shard["status"] != "waiting":
            continue
        claim = client.call("claim", run=run_id, node=node, ttl=ttl)
        rep.check(
            claim["id"] == shard["id"],
            Finding(CLASS_IDENTITY, "CLAIM_SHARD_ORDER",
                    "顺序领取分配到的分片与计划顺序不一致",
                    scenario=scenario, run=run_id, round=round_no,
                    shard=claim["id"], actual=claim["id"], expected=shard["id"]),
        )
        submit_claim(client, run_id, claim)
    return client.call("commit", run=run_id)


def drive_permuted_round(
    client: Client, rep: Report, scenario: str, run_id: str,
    nodes: list[str], permutation: list[int], round_no: int,
) -> dict[str, Any]:
    """先用不同节点领走全部待发分片，再按 ``permutation``（分片下标排列）提交。"""
    overview = client.overview()
    run = find_run(overview, run_id)
    shard_ids = [s["id"] for s in run["shards"]]
    rep.check(
        len(nodes) == len(shard_ids) and sorted(permutation) == list(range(len(shard_ids))),
        Finding(CLASS_FLOW, "BAD_PERMUTATION", "乱序驱动的节点数或排列不合法",
                scenario=scenario, run=run_id, round=round_no,
                actual={"shards": shard_ids, "nodes": nodes, "perm": permutation}),
    )
    claims: dict[str, dict[str, Any]] = {}
    for i, sid in enumerate(shard_ids):
        claim = client.call("claim", run=run_id, node=nodes[i], ttl=100)
        rep.check(
            claim["id"] == sid,
            Finding(CLASS_IDENTITY, "CLAIM_SHARD_ORDER",
                    "多节点预领时分配的分片与预期不符",
                    scenario=scenario, run=run_id, round=round_no,
                    shard=sid, actual=claim["id"], expected=sid),
        )
        claims[sid] = claim
    for idx in permutation:
        submit_claim(client, run_id, claims[shard_ids[idx]])
    return client.call("commit", run=run_id)


def drive_capacity_round(
    client: Client, rep: Report, scenario: str, run_id: str, round_no: int,
) -> dict[str, Any]:
    """容量驱动领取顺序（几何固定 [3,3,1]）。

    领取是服务端按“片序 + 容量过滤”选 candidates[0]，因此脚本化领取
    顺序为：cap1 节点只能拿尾片 ``r.3``（1 行）→ cap3 中节点拿到头片
    ``r.1``（片序最前的 3 行片）→ cap3 大节点拿到中片 ``r.2``。
    """
    expected_claims = [
        ("small", 1, f"{round_no}.3"),   # 尾片 1 行：唯一适配 cap1
        ("mid", 3, f"{round_no}.1"),     # 头片 3 行：片序最前的适配片
        ("big", 3, f"{round_no}.2"),     # 中片 3 行
    ]
    claims: dict[str, dict[str, Any]] = {}
    for node, cap, expected_sid in expected_claims:
        claim = client.call("claim", run=run_id, node=node, ttl=100)
        claims[expected_sid] = claim
        rep.check(
            claim["id"] == expected_sid and claim["lease"]["node"] == node,
            Finding(CLASS_IDENTITY, "CAPACITY_CLAIM_ORDER",
                    "节点容量过滤未按预期改变领取顺序/分片适配",
                    scenario=scenario, run=run_id, round=round_no, shard=expected_sid,
                    actual={"shard": claim["id"], "node": claim["lease"]["node"],
                            "capacity": cap},
                    expected={"shard": expected_sid, "node": node}),
        )
    # 完成顺序刻意为 头片 → 尾片 → 中片，与领取顺序不同
    for sid in (f"{round_no}.1", f"{round_no}.3", f"{round_no}.2"):
        submit_claim(client, run_id, claims[sid])
    return client.call("commit", run=run_id)


def drive_redispatch_round(
    client: Client, rep: Report, scenario: str, run_id: str,
    round_no: int, node: str = "n1",
) -> dict[str, Any]:
    """短租期过期重派：过期事件 → 旧尝试拒绝 → attempt+1 重领 → 新尝试提交。"""
    overview = client.overview()
    run = find_run(overview, run_id)
    first_id = run["shards"][0]["id"]

    first = client.call("claim", run=run_id, node=node, ttl=1)
    rep.check(
        first["id"] == first_id and first["attempt"] == 1
        and first["lease"]["deadline"] == 1,
        Finding(CLASS_IDENTITY, "REDISPATCH_FIRST_CLAIM",
                "重派场景首次领取身份/期限不符合预期（clock 起点为 0、ttl=1）",
                scenario=scenario, run=run_id, round=round_no, shard=first_id,
                actual=first.get("lease"), expected={"node": node, "attempt": 1, "deadline": 1}),
    )

    advanced = client.call("advance", steps=1)
    expired = [(e.get("run"), e.get("shard"), e.get("attempt"))
               for e in advanced.get("expired", [])]
    rep.check(
        (run_id, first_id, 1) in expired and advanced.get("clock") == 1,
        Finding(CLASS_IDENTITY, "LEASE_EXPIRED_EVENT",
                "时钟推进后未产生对应 (运行,分片,尝试1) 的过期事件",
                scenario=scenario, run=run_id, round=round_no, shard=first_id,
                actual={"clock": advanced.get("clock"), "expired": expired},
                expected={"clock": 1, "expired": [(run_id, first_id, 1)]}),
    )

    # 过期后的旧尝试（attempt=1）交回必须被拒
    assert_rejected(
        rep, client, scenario=scenario, code="STALE_ATTEMPT_AFTER_EXPIRE",
        action="submit", klass=CLASS_IDENTITY,
        payload={"run": run_id, "node": node, "shard": first_id, "attempt": 1},
        loc_run=run_id, loc_round=round_no, loc_shard=first_id,
    )

    # 同片重领，尝试号必须提升到 2，且旧领取身份不再有效
    reclamed = client.call("claim", run=run_id, node=node, ttl=100)
    rep.check(
        reclamed["id"] == first_id and reclamed["attempt"] == 2
        and reclamed["lease"]["attempt"] == 2,
        Finding(CLASS_IDENTITY, "RECLAIM_ATTEMPT_INCREMENT",
                "过期分片重领后尝试号未提升到 2",
                scenario=scenario, run=run_id, round=round_no, shard=first_id,
                actual={"attempt": reclamed["attempt"], "lease": reclamed["lease"]},
                expected={"attempt": 2}),
    )
    # 再用旧尝试号提交一次（即使新领取已在途），仍必须被拒
    assert_rejected(
        rep, client, scenario=scenario, code="STALE_ATTEMPT_AFTER_RECLAIM",
        action="submit", klass=CLASS_IDENTITY,
        payload={"run": run_id, "node": node, "shard": first_id, "attempt": 1},
        loc_run=run_id, loc_round=round_no, loc_shard=first_id,
    )
    submit_claim(client, run_id, reclamed)

    # 其余分片顺序完成
    overview = client.overview()
    run = find_run(overview, run_id)
    for shard in run["shards"]:
        if shard["id"] == first_id or shard["status"] != "waiting":
            continue
        claim = client.call("claim", run=run_id, node=node, ttl=100)
        rep.check(
            claim["id"] == shard["id"],
            Finding(CLASS_IDENTITY, "CLAIM_SHARD_ORDER",
                    "重派轮其余分片领取顺序异常",
                    scenario=scenario, run=run_id, round=round_no,
                    shard=shard["id"], actual=claim["id"], expected=shard["id"]),
        )
        submit_claim(client, run_id, claim)
    return client.call("commit", run=run_id)


# ---------------------------------------------------------------------------
# 通用：在给定 Client 上执行一个矩阵 Case 并逐轮对照
# ---------------------------------------------------------------------------

def run_case_against_client(
    client: Client, rep: Report, case: Case, *, label: str | None = None,
) -> dict[str, Any]:
    """执行一个完整 Case（建数据集/节点/运行 → 逐轮驱动 → Oracle 对照 → 事件审计）。

    返回标定信息（最大偏差等已累计进 ``rep``）。Harness 与变异服务器都可
    复用本函数，保证“同一套验证逻辑”既测真实服务也测变异体。
    """
    name = label or case.name
    spec = case.dataset_spec()
    ds_id = register_dataset(client, spec)
    register_nodes(client, case.nodes)
    overview = client.overview()
    rows = train_rows(overview, ds_id)

    run = client.call(
        "run", dataset=ds_id, rounds=case.rounds,
        rate=case.rate, shard_size=case.shard_size,
    )
    run_id = run["id"]
    initial_model = run["model"]
    chain = oracle.float_chain(rows, initial_model, case.rate, case.rounds)
    decimal_trace = oracle.decimal_chain(rows, initial_model, case.rate, case.rounds)

    start_model = copy.deepcopy(initial_model)
    committed = run
    t0 = time.perf_counter()
    for r in range(1, case.rounds + 1):
        if case.strategy == "sequential":
            node = case.nodes[0][0]
            committed = drive_sequential_round(client, rep, name, run_id, node, r)
        elif case.strategy == "permuted":
            node_names = [n for n, _ in case.nodes]
            committed = drive_permuted_round(
                client, rep, name, run_id, node_names,
                case.permutation or list(range(len(node_names))), r,
            )
        elif case.strategy == "capacity":
            committed = drive_capacity_round(client, rep, name, run_id, r)
        elif case.strategy == "redispatch":
            if r == 2:
                committed = drive_redispatch_round(
                    client, rep, name, run_id, r, node=case.nodes[0][0])
            else:
                committed = drive_sequential_round(
                    client, rep, name, run_id, case.nodes[0][0], r)
        else:  # pragma: no cover - 配置错误
            raise ValueError(f"未知策略 {case.strategy}")

        overview = client.overview()
        verify_committed_round(
            rep, scenario=name, run_id=run_id, overview=overview,
            committed_run=committed, round_no=r,
            chain_expected=chain[r - 1],
            actual_start_model=start_model, rate=case.rate,
        )
        start_model = copy.deepcopy(committed["model"])

    elapsed = time.perf_counter() - t0
    verify_decimal_chain(
        rep, scenario=name, run_id=run_id,
        overview=client.overview(), committed_run=committed,
        decimal_trace=decimal_trace,
    )
    audit_event_stream(
        rep, scenario=name, overview=client.overview(), expected_runs=[run_id],
    )
    stats = {
        "name": name, "run": run_id, "dataset": spec["key"],
        "shard_size": case.shard_size, "rounds": case.rounds,
        "strategy": case.strategy, "elapsed": elapsed,
        "max_float_abs": rep.max_float_abs, "max_float_rel": rep.max_float_rel,
    }
    rep.scenario_stats.append(stats)
    return stats


def run_matrix() -> tuple[Report, list[dict[str, Any]]]:
    """对全部矩阵 Case 各起一个独立真实 HTTP 服务执行。"""
    import traceback

    total = Report("numeric-matrix")
    stats_all: list[dict[str, Any]] = []
    for case in matrix_cases():
        rep = Report(case.name)
        harness: Harness | None = Harness(case.name)
        try:
            stats = run_case_against_client(harness.client, rep, case)
            stats_all.append(stats)
            total.merge(rep)
            status = "PASS" if rep.ok else "FAIL"
            print(f"  [{status}] {case.name:<38} 轮数={case.rounds} "
                  f"策略={case.strategy:<10} 耗时={stats['elapsed']:.2f}s "
                  f"最大相对偏差={rep.max_float_rel:.2e}")
            for finding in rep.findings:
                print("    " + finding.render().replace("\n", "\n    "))
        except Exception as exc:  # 单场景崩溃不应吞掉其余覆盖
            traceback.print_exc()
            rep.add(Finding(
                CLASS_FLOW, "SCENARIO_EXCEPTION",
                f"矩阵场景 {case.name} 执行异常：{type(exc).__name__}: {exc}",
                scenario=case.name, actual=repr(exc),
            ))
            total.merge(rep)
            print(f"  [ERROR] {case.name}: {type(exc).__name__}: {exc}")
        finally:
            if harness is not None:
                harness.close()
    return total, stats_all


# ---------------------------------------------------------------------------
# 生命周期场景 1：暂停/继续语义
# ---------------------------------------------------------------------------

def scenario_pause_resume() -> Report:
    rep = Report("pause-resume")
    scenario = "pause-resume"
    h = Harness(scenario)
    try:
        spec = ds_canonical5()
        ds_id = register_dataset(h.client, spec)
        register_nodes(h.client, [("n1", 1000), ("n2", 1000)])
        run = h.client.call("run", dataset=ds_id, rounds=3, rate=0.05, shard_size=2)
        rid = run["id"]
        rows = train_rows(h.client.overview(), ds_id)
        chain = oracle.float_chain(rows, run["model"], 0.05, 3)

        # 领取第 1 轮首片（2 行），TTL 充足
        first = h.client.call("claim", run=rid, node="n1", ttl=10)
        rep.check(first["id"] == "1.1" and first["attempt"] == 1,
                  Finding(CLASS_IDENTITY, "PAUSE_SCENARIO_SETUP",
                          "暂停场景首片领取不符合预期", scenario=scenario, run=rid,
                          actual=first.get("id"), expected="1.1"))

        paused = h.client.call("pause", run=rid)
        rep.check(paused["status"] == "paused",
                  Finding(CLASS_FLOW, "PAUSE_STATUS", "暂停后运行状态不是 paused",
                          scenario=scenario, run=rid, actual=paused.get("status"),
                          expected="paused"))

        # 暂停期间：领取 / 提交 / 屏障 / 时钟推进全部禁止
        assert_rejected(rep, h.client, scenario=scenario, code="PAUSE_CLAIM_REJECTED",
                        action="claim", klass=CLASS_FLOW,
                        payload={"run": rid, "node": "n2", "ttl": 5},
                        loc_run=rid, loc_round=1)
        assert_rejected(rep, h.client, scenario=scenario, code="PAUSE_SUBMIT_REJECTED",
                        action="submit", klass=CLASS_FLOW,
                        payload={"run": rid, "node": "n1", "shard": "1.1", "attempt": 1},
                        loc_run=rid, loc_round=1, loc_shard="1.1")
        assert_rejected(rep, h.client, scenario=scenario, code="PAUSE_COMMIT_REJECTED",
                        action="commit", klass=CLASS_FLOW,
                        payload={"run": rid}, loc_run=rid, loc_round=1)
        assert_rejected(rep, h.client, scenario=scenario, code="PAUSE_ADVANCE_REJECTED",
                        action="advance", klass=CLASS_FLOW,
                        payload={"steps": 5}, expect_substring="暂停",
                        loc_run=rid)

        ov = h.client.overview()
        rep.check(ov["clock"] == 0,
                  Finding(CLASS_FLOW, "CLOCK_FROZEN_WHILE_PAUSED",
                          "暂停期间逻辑时钟被推进", scenario=scenario,
                          actual=ov["clock"], expected=0))
        run_state = find_run(ov, rid)
        shard11 = next(s for s in run_state["shards"] if s["id"] == "1.1")
        rep.check(
            shard11["status"] == "leased" and shard11["lease"] ==
            {"node": "n1", "deadline": 10, "attempt": 1},
            Finding(CLASS_IDENTITY, "LEASE_SURVIVES_PAUSE",
                    "暂停后在途领取身份/期限未原样保留",
                    scenario=scenario, run=rid, round=1, shard="1.1",
                    actual=shard11.get("lease"),
                    expected={"node": "n1", "deadline": 10, "attempt": 1}),
        )

        resumed = h.client.call("resume", run=rid)
        rep.check(resumed["status"] == "running",
                  Finding(CLASS_FLOW, "RESUME_STATUS", "继续后运行状态不是 running",
                          scenario=scenario, run=rid, actual=resumed.get("status"),
                          expected="running"))

        # 恢复后推进 3 步：clock=3，未过 deadline=10，原领取仍有效
        advanced = h.client.call("advance", steps=3)
        rep.check(advanced["clock"] == 3 and advanced["expired"] == [],
                  Finding(CLASS_IDENTITY, "NO_EXPIRY_AFTER_RESUME",
                          "恢复后未到期限的领取被误回收",
                          scenario=scenario, run=rid,
                          actual={"clock": advanced["clock"],
                                  "expired": advanced["expired"]},
                          expected={"clock": 3, "expired": []}))
        submit_claim(h.client, rid, first)  # 原 attempt=1 仍可交回

        # 完成第 1 轮剩余两片（1.2 两行、1.3 单行尾片）
        committed = drive_sequential_round(h.client, rep, scenario, rid, "n1", 1)
        # 注意 drive 会对已 done 的 1.1 跳过；它内部又调了一次 commit——
        # 但此时第 1 轮尚未 commit，1.1 已 done，其余两片由驱动领取提交，
        # 驱动末尾的 commit 正是第 1 轮屏障。
        verify_committed_round(
            rep, scenario=scenario, run_id=rid, overview=h.client.overview(),
            committed_run=committed, round_no=1, chain_expected=chain[0],
            actual_start_model=run["model"], rate=0.05,
        )
        start_model = copy.deepcopy(committed["model"])

        # 后续两轮正常跑完，逐轮对照
        for r in (2, 3):
            committed = drive_sequential_round(h.client, rep, scenario, rid, "n1", r)
            verify_committed_round(
                rep, scenario=scenario, run_id=rid, overview=h.client.overview(),
                committed_run=committed, round_no=r, chain_expected=chain[r - 1],
                actual_start_model=start_model, rate=0.05,
            )
            start_model = copy.deepcopy(committed["model"])
        verify_decimal_chain(
            rep, scenario=scenario, run_id=rid, overview=h.client.overview(),
            committed_run=committed,
            decimal_trace=oracle.decimal_chain(rows, run["model"], 0.05, 3),
        )
        audit_event_stream(
            rep, scenario=scenario, overview=h.client.overview(),
            expected_runs=[rid], expect_pause_resume=True,
        )
        return rep
    finally:
        h.close()


# ---------------------------------------------------------------------------
# 生命周期场景 2：轮次边界制品 → 恢复新运行 → 重启续跑 → 旧运行原样
# ---------------------------------------------------------------------------

def scenario_artifact_recovery_restart() -> Report:
    rep = Report("artifact-recovery-restart")
    scenario = "artifact-restart"
    h = Harness(scenario)
    r1_model_after_r1: dict[str, Any] | None = None
    a1_id: str | None = None
    r1_id: str | None = None
    r2_id: str | None = None
    try:
        spec = ds_canonical5()
        ds_id = register_dataset(h.client, spec)
        register_nodes(h.client, [("worker", 1000)])
        rows = train_rows(h.client.overview(), ds_id)

        # ---- R1：跑完第 1 轮并对照 ----
        r1 = h.client.call("run", dataset=ds_id, rounds=4, rate=0.05, shard_size=2)
        r1_id = r1["id"]
        r1_chain = oracle.float_chain(rows, r1["model"], 0.05, 4)
        committed = drive_sequential_round(h.client, rep, scenario, r1_id, "worker", 1)
        verify_committed_round(
            rep, scenario=scenario, run_id=r1_id, overview=h.client.overview(),
            committed_run=committed, round_no=1, chain_expected=r1_chain[0],
            actual_start_model=r1["model"], rate=0.05,
        )
        r1_model_after_r1 = copy.deepcopy(committed["model"])

        # ---- 轮次边界保存制品 A1（内容寻址；重复保存幂等且不新增事件） ----
        a1 = h.client.call("artifact", run=r1_id)
        a1_id = a1["id"]
        rep.check(
            a1["round"] == 1 and a1["model"] == r1_model_after_r1
            and a1["dataset"] == ds_id and a1["plan"]["rounds"] == 4
            and a1["plan"]["shard_size"] == 2 and a1["plan"]["rate"] == 0.05,
            Finding(CLASS_FLOW, "ARTIFACT_BOUNDARY_CONTENT",
                    "制品内容（轮号/完整权重/原始计划身份）与轮边界快照不符",
                    scenario=scenario, run=r1_id, round=1,
                    actual={"round": a1.get("round"), "model": a1.get("model"),
                            "dataset": a1.get("dataset")},
                    expected={"round": 1, "model": r1_model_after_r1,
                             "dataset": ds_id}),
        )
        a1_again = h.client.call("artifact", run=r1_id)
        rep.check(a1_again["id"] == a1_id,
                  Finding(CLASS_FLOW, "ARTIFACT_CONTENT_ADDRESSING",
                          "同一轮边界重复保存应得到同一内容寻址制品",
                          scenario=scenario, run=r1_id,
                          actual=a1_again["id"], expected=a1_id))

        # ---- 非轮边界禁止制品化：领走第 2 轮首片后保存必须 400 ----
        c_r1_r2 = h.client.call("claim", run=r1_id, node="worker", ttl=100)
        rep.check(c_r1_r2["id"] == "2.1",
                  Finding(CLASS_IDENTITY, "ARTIFACT_SCENARIO_CLAIM",
                          "制品边界场景第 2 轮首片领取异常", scenario=scenario,
                          run=r1_id, round=2, actual=c_r1_r2.get("id"), expected="2.1"))
        assert_rejected(
            rep, h.client, scenario=scenario, code="ARTIFACT_MIDROUND_REJECTED",
            action="artifact", klass=CLASS_FLOW,
            payload={"run": r1_id}, expect_substring="轮次边界",
            loc_run=r1_id, loc_round=2,
        )

        # ---- 从 A1 恢复 R2：新运行、同模型、轮号从 2 开始、固定数据契约 ----
        restored = h.client.call("restore", artifact=a1_id, rounds=3)
        r2_id = restored["id"]
        rep.check(
            restored["parent"] == a1_id
            and restored["model"] == r1_model_after_r1
            and restored["round"] == 2 and restored["completed"] == 1
            and restored["plan"]["dataset"] == ds_id
            and restored["plan"]["shard_size"] == 2
            and restored["plan"]["rate"] == 0.05
            and restored["plan"]["rounds"] == 3
            and restored["shards"][0]["id"] == "2.1",
            Finding(CLASS_FLOW, "RESTORE_LINEAGE",
                    "恢复运行的血统/模型/轮号/数据契约不符合规定",
                    scenario=scenario, run=r2_id,
                    actual={"parent": restored.get("parent"),
                            "round": restored.get("round"),
                            "completed": restored.get("completed"),
                            "model": restored.get("model"),
                            "plan": restored.get("plan"),
                            "first_shard": restored["shards"][0]["id"]},
                    expected={"parent": a1_id, "round": 2, "completed": 1,
                              "model": r1_model_after_r1,
                              "dataset": ds_id, "shard_size": 2, "rate": 0.05,
                              "rounds": 3, "first_shard": "2.1"}),
        )
        # 目标轮不允许超过制品轮（须 >= artifact.round+1=2）
        assert_rejected(rep, h.client, scenario=scenario,
                        code="RESTORE_TARGET_TOO_LOW", action="restore",
                        klass=CLASS_FLOW,
                        payload={"artifact": a1_id, "rounds": 1},
                        loc_run=r2_id)
        assert_rejected(rep, h.client, scenario=scenario,
                        code="RESTORE_UNKNOWN_ARTIFACT", action="evaluate",
                        klass=CLASS_FLOW, payload={"artifact": "does-not-exist"})

        # ---- 旧运行 R1 不被恢复操作改动：仍停在第 2 轮、历史仅 1 条 ----
        ov = h.client.overview()
        r1_state = find_run(ov, r1_id)
        rep.check(
            len(r1_state["history"]) == 1 and r1_state["model"] == r1_model_after_r1
            and r1_state["round"] == 2,
            Finding(CLASS_FLOW, "SOURCE_RUN_UNCHANGED",
                    "恢复后源运行（旧运行）状态/历史被改动",
                    scenario=scenario, run=r1_id,
                    actual={"history_len": len(r1_state["history"]),
                            "round": r1_state["round"], "model": r1_state["model"]},
                    expected={"history_len": 1, "round": 2,
                              "model": r1_model_after_r1}),
        )

        # ---- 留出评估与固定预测：独立 Oracle 复算 + 推断/评估一致性 ----
        evaluated = h.client.call("evaluate", artifact=a1_id)
        hold = holdout_rows(h.client.overview(), ds_id)
        exp_eval = oracle.evaluate_float(hold, a1["model"])
        rep.check(len(evaluated["rows"]) == len(hold),
                  Finding(CLASS_NUMERIC, "EVAL_ROW_COUNT", "留出评估行数不符",
                          scenario=scenario, run=r1_id,
                          actual=len(evaluated["rows"]), expected=len(hold)))
        for got, exp in zip(evaluated["rows"], exp_eval):
            ok, ad, rd, tol = within(got["prediction"], exp["prediction"],
                                     verify.RTOL, verify.ATOL)
            rep.check(ok, Finding(CLASS_NUMERIC, "EVAL_PREDICTION_MISMATCH",
                                  "留出预测与独立 Oracle 不一致",
                                  scenario=scenario, run=r1_id,
                                  actual=got["prediction"], expected=exp["prediction"],
                                  diff=ad, tol=tol))
            rep.check(got["id"] == exp["id"],
                      Finding(CLASS_IDENTITY, "EVAL_ROW_IDENTITY",
                              "评估行身份与留出分区顺序不符",
                              scenario=scenario, run=r1_id,
                              actual=got["id"], expected=exp["id"]))
        ok, ad, rd, tol = within(evaluated["mse"],
                                 oracle.math.fsum(r["square"] for r in exp_eval) / len(exp_eval),
                                 verify.RTOL, verify.ATOL)
        rep.check(ok, Finding(CLASS_NUMERIC, "EVAL_MSE_MISMATCH",
                              "留出 MSE 与独立 Oracle 不一致",
                              scenario=scenario, run=r1_id,
                              actual=evaluated["mse"],
                              expected=oracle.math.fsum(r["square"] for r in exp_eval) / len(exp_eval),
                              diff=ad, tol=tol))

        inferred = h.client.call(
            "infer", artifact=a1_id, vectors=[r["x"] for r in hold])
        for got_pred, eval_row in zip(inferred["predictions"], evaluated["rows"]):
            rep.check(got_pred == eval_row["prediction"],
                      Finding(CLASS_NUMERIC, "INFER_EVAL_CONSISTENCY",
                              "固定预测与同制品评估预测不一致（应逐位相同）",
                              scenario=scenario, run=r1_id,
                              actual=got_pred, expected=eval_row["prediction"]))
        assert_rejected(rep, h.client, scenario=scenario,
                        code="INFER_WIDTH_MISMATCH", action="infer",
                        klass=CLASS_FLOW,
                        payload={"artifact": a1_id, "vectors": [[1.0, 2.0]]})

        # ---- 重启：同一 SQLite 文件新进程内新服务，快照与在途领取都保留 ----
        before_restart = h.client.overview()
        h.restart()
        after_restart = h.client.overview()
        rep.check(
            [e["seq"] for e in after_restart["events"]]
            == [e["seq"] for e in before_restart["events"]]
            and after_restart["clock"] == before_restart["clock"]
            and {r["id"] for r in after_restart["runs"]} == {r["id"] for r in before_restart["runs"]}
            and a1_id in {a["id"] for a in after_restart["artifacts"]},
            Finding(CLASS_FLOW, "RESTART_STATE_LOSS",
                    "重启后事件序列/时钟/运行/制品快照未完整恢复",
                    scenario=scenario,
                    actual={"events": len(after_restart["events"]),
                            "clock": after_restart["clock"],
                            "runs": [r["id"] for r in after_restart["runs"]]},
                    expected={"events": len(before_restart["events"]),
                              "clock": before_restart["clock"],
                              "runs": [r["id"] for r in before_restart["runs"]]}),
        )
        # 重启前 R1 2.1 的在途领取身份必须仍然有效并可交回
        submit_claim(h.client, r1_id, c_r1_r2)

        # ---- 重启后续跑 R1 第 2、3 轮（R1 计划 4 轮） ----
        committed_r1_r2 = drive_sequential_round(
            h.client, rep, scenario, r1_id, "worker", 2)
        verify_committed_round(
            rep, scenario=scenario, run_id=r1_id, overview=h.client.overview(),
            committed_run=committed_r1_r2, round_no=2, chain_expected=r1_chain[1],
            actual_start_model=r1_model_after_r1, rate=0.05,
        )
        r1_model_after_r2 = copy.deepcopy(committed_r1_r2["model"])
        committed_r1_r3 = drive_sequential_round(
            h.client, rep, scenario, r1_id, "worker", 3)
        verify_committed_round(
            rep, scenario=scenario, run_id=r1_id, overview=h.client.overview(),
            committed_run=committed_r1_r3, round_no=3, chain_expected=r1_chain[2],
            actual_start_model=r1_model_after_r2, rate=0.05,
        )

        # ---- 重启后跑恢复运行 R2 的第 2、3 轮（Oracle 从 A1 权重分叉） ----
        r2_chain = oracle.float_chain(rows, a1["model"], 0.05, 2)
        committed_r2_r2 = drive_sequential_round(
            h.client, rep, scenario, r2_id, "worker", 2)
        verify_committed_round(
            rep, scenario=scenario, run_id=r2_id, overview=h.client.overview(),
            committed_run=committed_r2_r2, round_no=2, chain_expected=r2_chain[0],
            actual_start_model=a1["model"], rate=0.05,
        )
        r2_model_after_r2 = copy.deepcopy(committed_r2_r2["model"])
        committed_r2_r3 = drive_sequential_round(
            h.client, rep, scenario, r2_id, "worker", 3)
        verify_committed_round(
            rep, scenario=scenario, run_id=r2_id, overview=h.client.overview(),
            committed_run=committed_r2_r3, round_no=3, chain_expected=r2_chain[1],
            actual_start_model=r2_model_after_r2, rate=0.05,
        )
        rep.check(committed_r2_r3["status"] == "complete" and committed_r2_r3["shards"] == [],
                  Finding(CLASS_FLOW, "RESTORED_RUN_COMPLETE",
                          "恢复运行完成目标轮后状态应为 complete 且清空分片",
                          scenario=scenario, run=r2_id,
                          actual={"status": committed_r2_r3.get("status"),
                                  "shards": committed_r2_r3.get("shards")},
                          expected={"status": "complete", "shards": []}))

        # 制品 A1 内容始终未变（内容寻址不可变）
        ov_final = h.client.overview()
        a1_final = next(a for a in ov_final["artifacts"] if a["id"] == a1_id)
        rep.check(a1_final["model"] == r1_model_after_r1,
                  Finding(CLASS_FLOW, "ARTIFACT_IMMUTABLE",
                          "制品模型在后续训练/恢复后被改写",
                          scenario=scenario, run=r1_id, artifact=a1_id))

        audit_event_stream(
            rep, scenario=scenario, overview=ov_final,
            expected_runs=[r1_id, r2_id],
        )
        return rep
    finally:
        h.close()


# ---------------------------------------------------------------------------
# 生命周期场景 3：新旧运行交错的身份与事件序列 + 分叉确定性
# ---------------------------------------------------------------------------

def scenario_interleave() -> Report:
    rep = Report("interleave-identity")
    scenario = "interleave"
    h = Harness(scenario)
    try:
        spec = ds_capacity7()
        ds_id = register_dataset(h.client, spec)
        register_nodes(h.client, [
            ("small", 1), ("mid", 3), ("big", 3), ("extra", 1000),
        ])
        rows = train_rows(h.client.overview(), ds_id)

        r1 = h.client.call("run", dataset=ds_id, rounds=2, rate=0.05, shard_size=3)
        r2 = h.client.call("run", dataset=ds_id, rounds=2, rate=0.05, shard_size=3)
        r1_id, r2_id = r1["id"], r2["id"]
        rep.check(r1_id != r2_id,
                  Finding(CLASS_IDENTITY, "INTERLEAVE_RUN_IDS",
                          "交错场景两个运行的身份必须不同", scenario=scenario,
                          actual=[r1_id, r2_id]))
        chain1 = oracle.float_chain(rows, r1["model"], 0.05, 2)
        chain2 = oracle.float_chain(rows, r2["model"], 0.05, 2)

        # ---- R1 第 1 轮：cap1 节点抢先领到单行尾片 1.3（领取顺序被容量改写） ----
        c_r1_tail = h.client.call("claim", run=r1_id, node="small", ttl=100)
        rep.check(c_r1_tail["id"] == "1.3",
                  Finding(CLASS_IDENTITY, "INTERLEAVE_CAP_TAIL",
                          "交错场景 R1 首领应为容量适配的尾片 1.3（仅 1 行）",
                          scenario=scenario, run=r1_id, round=1,
                          shard="1.3", actual=c_r1_tail["id"], expected="1.3"))

        # 同一节点在任一运行中有在途领取时，跨运行也不能再领（全局忙闲）
        assert_rejected(
            rep, h.client, scenario=scenario, code="BUSY_NODE_CROSS_RUN",
            action="claim", klass=CLASS_IDENTITY,
            payload={"run": r2_id, "node": "small", "ttl": 5},
            expect_substring="在途", loc_run=r2_id, loc_round=1,
        )

        # ---- R2 同时领取头片/中片（各 3 行，与 R1 的尾片并存于不同节点） ----
        c_r2_head = h.client.call("claim", run=r2_id, node="big", ttl=100)
        c_r2_mid = h.client.call("claim", run=r2_id, node="mid", ttl=100)
        rep.check(
            c_r2_head["id"] == "1.1" and c_r2_mid["id"] == "1.2",
            Finding(CLASS_IDENTITY, "INTERLEAVE_R2_CLAIMS",
                    "R2 容量节点应分别领到 1.1/1.2",
                    scenario=scenario, run=r2_id, round=1,
                    actual=[c_r2_head["id"], c_r2_mid["id"]],
                    expected=["1.1", "1.2"]),
        )

        # ---- 跨运行/跨节点/跨分片的错误身份交回必须全部拒绝 ----
        assert_rejected(
            rep, h.client, scenario=scenario, code="WRONG_RUN_SHARD",
            action="submit", klass=CLASS_IDENTITY,
            payload={"run": r1_id, "node": "big", "shard": "1.1", "attempt": 1},
            loc_run=r1_id, loc_round=1, loc_shard="1.1",
        )
        assert_rejected(
            rep, h.client, scenario=scenario, code="WRONG_NODE_LEASE",
            action="submit", klass=CLASS_IDENTITY,
            payload={"run": r2_id, "node": "small", "shard": "1.1", "attempt": 1},
            loc_run=r2_id, loc_round=1, loc_shard="1.1",
        )
        assert_rejected(
            rep, h.client, scenario=scenario, code="NOT_LEASED_SHARD",
            action="submit", klass=CLASS_IDENTITY,
            payload={"run": r2_id, "node": "small", "shard": "1.3", "attempt": 1},
            loc_run=r2_id, loc_round=1, loc_shard="1.3",
        )

        # R1 尾片合法交回（small 释放）
        submit_claim(h.client, r1_id, c_r1_tail)

        # R2 按 中→头 顺序提交，再用 small 领 R2 尾片并提交，然后屏障
        submit_claim(h.client, r2_id, c_r2_mid)
        submit_claim(h.client, r2_id, c_r2_head)
        c_r2_tail = h.client.call("claim", run=r2_id, node="small", ttl=100)
        rep.check(c_r2_tail["id"] == "1.3" and c_r2_tail["attempt"] == 1,
                  Finding(CLASS_IDENTITY, "INTERLEAVE_R2_TAIL",
                          "small 释放后应能领取 R2 的尾片（运行身份互不串用）",
                          scenario=scenario, run=r2_id, round=1, shard="1.3",
                          actual={"id": c_r2_tail["id"], "attempt": c_r2_tail["attempt"]},
                          expected={"id": "1.3", "attempt": 1}))
        submit_claim(h.client, r2_id, c_r2_tail)
        committed_r2_r1 = h.client.call("commit", run=r2_id)
        verify_committed_round(
            rep, scenario=scenario, run_id=r2_id, overview=h.client.overview(),
            committed_run=committed_r2_r1, round_no=1, chain_expected=chain2[0],
            actual_start_model=r2["model"], rate=0.05,
        )
        r2_model_after_r1 = copy.deepcopy(committed_r2_r1["model"])

        # R1 补齐头/中片，按 中→头 乱序提交后屏障
        c_r1_head = h.client.call("claim", run=r1_id, node="big", ttl=100)
        c_r1_mid = h.client.call("claim", run=r1_id, node="mid", ttl=100)
        rep.check(c_r1_head["id"] == "1.1" and c_r1_mid["id"] == "1.2",
                  Finding(CLASS_IDENTITY, "INTERLEAVE_R1_REMAIN",
                          "R1 剩余分片领取身份异常", scenario=scenario,
                          run=r1_id, round=1,
                          actual=[c_r1_head["id"], c_r1_mid["id"]],
                          expected=["1.1", "1.2"]))
        submit_claim(h.client, r1_id, c_r1_mid)
        submit_claim(h.client, r1_id, c_r1_head)
        committed_r1_r1 = h.client.call("commit", run=r1_id)
        verify_committed_round(
            rep, scenario=scenario, run_id=r1_id, overview=h.client.overview(),
            committed_run=committed_r1_r1, round_no=1, chain_expected=chain1[0],
            actual_start_model=r1["model"], rate=0.05,
        )
        r1_model_after_r1 = copy.deepcopy(committed_r1_r1["model"])

        # R2 第 2 轮用 extra 顺序跑完并对照
        committed_r2_r2 = drive_sequential_round(
            h.client, rep, scenario, r2_id, "extra", 2)
        verify_committed_round(
            rep, scenario=scenario, run_id=r2_id, overview=h.client.overview(),
            committed_run=committed_r2_r2, round_no=2, chain_expected=chain2[1],
            actual_start_model=r2_model_after_r1, rate=0.05,
        )

        # ---- R1 轮边界制品 A，恢复分叉 R3（与 R1 同权重同计划） ----
        artifact = h.client.call("artifact", run=r1_id)
        a_id = artifact["id"]
        rep.check(artifact["round"] == 1 and artifact["model"] == r1_model_after_r1,
                  Finding(CLASS_FLOW, "INTERLEAVE_ARTIFACT",
                          "交错场景 R1 边界制品快照不符", scenario=scenario,
                          run=r1_id, round=1))
        r3 = h.client.call("restore", artifact=a_id, rounds=2)
        r3_id = r3["id"]
        rep.check(
            r3["parent"] == a_id and r3["model"] == r1_model_after_r1 and r3["round"] == 2,
            Finding(CLASS_FLOW, "INTERLEAVE_RESTORE",
                    "交错恢复运行血统/起点不符", scenario=scenario, run=r3_id,
                    actual={"parent": r3.get("parent"), "round": r3.get("round")},
                    expected={"parent": a_id, "round": 2}),
        )
        chain3 = oracle.float_chain(rows, r1_model_after_r1, 0.05, 1)

        # ---- R1 与 R3 的第 2 轮交错：R1 头片走过期重派，R3 头片由 extra 持有 ----
        c_r1_21 = h.client.call("claim", run=r1_id, node="big", ttl=1)
        c_r3_21 = h.client.call("claim", run=r3_id, node="extra", ttl=100)
        rep.check(c_r1_21["id"] == "2.1" and c_r3_21["id"] == "2.1",
                  Finding(CLASS_IDENTITY, "CROSS_RUN_SAME_SHARD_ID",
                          "不同运行的同轮分片 id 相同是合法的，身份必须靠 run 区分",
                          scenario=scenario,
                          actual={"r1": c_r1_21["id"], "r3": c_r3_21["id"]},
                          expected="both 2.1"))
        advanced = h.client.call("advance", steps=1)
        expired_pairs = {(e["run"], e["shard"]) for e in advanced["expired"]}
        scope_ok = ({(r1_id, "2.1")} <= expired_pairs
                    and (r3_id, "2.1") not in expired_pairs)
        rep.check(
            scope_ok,
            Finding(CLASS_IDENTITY, "INTERLEAVE_EXPIRE_SCOPE",
                    "时钟推进的过期回收必须按运行/领取身份精确作用",
                    scenario=scenario,
                    actual=sorted(expired_pairs),
                    expected={"must_contain": [f"{r1_id}/2.1"],
                              "must_not_contain": [f"{r3_id}/2.1"]}),
        )
        assert_rejected(
            rep, h.client, scenario=scenario, code="INTERLEAVE_STALE_R1",
            action="submit", klass=CLASS_IDENTITY,
            payload={"run": r1_id, "node": "big", "shard": "2.1", "attempt": 1},
            loc_run=r1_id, loc_round=2, loc_shard="2.1",
        )
        c_r1_21_retry = h.client.call("claim", run=r1_id, node="big", ttl=100)
        rep.check(c_r1_21_retry["attempt"] == 2,
                  Finding(CLASS_IDENTITY, "INTERLEAVE_RETRY_ATTEMPT",
                          "R1 重派尝试号应为 2", scenario=scenario,
                          run=r1_id, round=2, shard="2.1",
                          actual=c_r1_21_retry["attempt"], expected=2))
        submit_claim(h.client, r1_id, c_r1_21_retry)
        submit_claim(h.client, r3_id, c_r3_21)

        # R1 第 2 轮剩余：mid(cap3) 领 2.2（3 行）、small(cap1) 领 2.3（1 行）
        c_r1_22 = h.client.call("claim", run=r1_id, node="mid", ttl=100)
        c_r1_23 = h.client.call("claim", run=r1_id, node="small", ttl=100)
        rep.check(c_r1_22["id"] == "2.2" and c_r1_23["id"] == "2.3",
                  Finding(CLASS_IDENTITY, "INTERLEAVE_R1_R2_REMAIN",
                          "R1 第 2 轮容量分片分配异常", scenario=scenario,
                          run=r1_id, round=2,
                          actual=[c_r1_22["id"], c_r1_23["id"]],
                          expected=["2.2", "2.3"]))
        submit_claim(h.client, r1_id, c_r1_22)
        submit_claim(h.client, r1_id, c_r1_23)
        committed_r1_r2 = h.client.call("commit", run=r1_id)
        verify_committed_round(
            rep, scenario=scenario, run_id=r1_id, overview=h.client.overview(),
            committed_run=committed_r1_r2, round_no=2, chain_expected=chain1[1],
            actual_start_model=r1_model_after_r1, rate=0.05,
        )

        # R3 第 2 轮剩余两片由 extra 顺序完成
        committed_r3_r2 = drive_sequential_round(
            h.client, rep, scenario, r3_id, "extra", 2)
        verify_committed_round(
            rep, scenario=scenario, run_id=r3_id, overview=h.client.overview(),
            committed_run=committed_r3_r2, round_no=2, chain_expected=chain3[0],
            actual_start_model=r1_model_after_r1, rate=0.05,
        )

        # 分叉确定性：R1 与 R3 从同一制品权重、同一计划/数据出发，
        # 尽管领取/完成顺序与重派不同，最终权重必须一致（归约与顺序无关）。
        w_ok, w_ad, w_rd, w_tol = within(
            committed_r1_r2["model"]["weights"][0],
            committed_r3_r2["model"]["weights"][0], verify.RTOL, verify.ATOL)
        b_ok, b_ad, b_rd, b_tol = within(
            committed_r1_r2["model"]["bias"],
            committed_r3_r2["model"]["bias"], verify.RTOL, verify.ATOL)
        rep.check(w_ok and b_ok,
                  Finding(CLASS_NUMERIC, "FORK_DETERMINISM",
                          "同一制品分叉的两个运行在不同执行顺序下最终权重不一致",
                          scenario=scenario, run=f"{r1_id} vs {r3_id}", round=2,
                          actual={"r1": committed_r1_r2["model"],
                                  "r3": committed_r3_r2["model"]},
                          expected="两运行权重逐分量相等（容差内）",
                          diff=max(w_ad, b_ad), tol=verify.RTOL))

        ov = h.client.overview()
        audit_event_stream(
            rep, scenario=scenario, overview=ov,
            expected_runs=[r1_id, r2_id, r3_id],
        )
        # 运行身份总览：三个运行共存且血统正确
        ov_runs = {r["id"]: r for r in ov["runs"]}
        rep.check(
            {r1_id, r2_id, r3_id} <= set(ov_runs)
            and ov_runs[r3_id]["parent"] == a_id
            and ov_runs[r1_id]["status"] == "complete"
            and ov_runs[r3_id]["status"] == "complete"
            and ov_runs[r2_id]["status"] == "complete",
            Finding(CLASS_FLOW, "INTERLEAVE_RUN_COEXIST",
                    "新旧运行交错后身份/状态集合不符合预期",
                    scenario=scenario,
                    actual={rid: {"status": ov_runs.get(rid, {}).get("status"),
                                  "parent": ov_runs.get(rid, {}).get("parent")}
                            for rid in (r1_id, r2_id, r3_id)},
                    expected="R1/R2/R3 共存；R1/R2/R3 均 complete；R3.parent=A"),
        )
        return rep
    finally:
        h.close()


def run_lifecycle() -> Report:
    import traceback

    total = Report("lifecycle")
    for fn in (scenario_pause_resume, scenario_artifact_recovery_restart,
               scenario_interleave):
        print(f"  ▶ 生命周期场景 {fn.__name__} ...")
        rep = Report(fn.__name__)
        try:
            rep = fn()
        except Exception as exc:  # 单生命周期场景失败不阻断其余场景
            traceback.print_exc()
            rep.add(Finding(
                CLASS_FLOW, "LIFECYCLE_SCENARIO_EXCEPTION",
                f"生命周期场景 {fn.__name__} 执行异常：{type(exc).__name__}: {exc}",
                scenario=fn.__name__, actual=repr(exc),
            ))
        total.merge(rep)
        print(f"    [{'PASS' if rep.ok else 'FAIL'}] {fn.__name__} "
              f"检查 {rep.checks} 项，发现 {len(rep.findings)} 条")
        for finding in rep.findings:
            print("    " + finding.render().replace("\n", "\n    "))
    return total
