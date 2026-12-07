"""验证引擎：把真实 HTTP 流程的逐轮结果与独立 Oracle 对照，并分类记录发现。

三类核心错误族（与发布回归的诊断目标一一对应）：

* ``NUMERIC``  数值归约错误 —— 片梯度、样本数加权归约或权重更新与
   独立不分片参考超出浮点容差；定位到 ``scenario/run/round/field``。
* ``COVERAGE`` 样本覆盖错误 —— 某轮分片行身份并集不是训练集的恰好一次
   覆盖（缺行、多行、重复行、n 不符）；定位到 ``run/round/shard``。
* ``IDENTITY`` 尝试身份错误 —— 领取尝试号 / 租期 / 节点 / 运行身份或事件
   序列违例（过期尝试被接受、旧运行事件串入、序号不连续等）；定位到
   ``run/round/shard/seq``。

另有 ``FLOW`` 用于暂停继续、制品边界、恢复血统、重启等状态机/生命周期
核对失败。每条 :class:`Finding` 都带可定位坐标与实测/期望值，报告按类
聚合，失败信息可直接追到对应轮次或运行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from . import oracle

# ---------------------------------------------------------------------------
# 浮点容差策略（依据见 tests/README.md “浮点容差依据”，run_regression 会
# 打印全矩阵实测最大偏差做标定）：
#
# * 生产路径与 float Oracle 都是 binary64 + math.fsum，数学定义相同，差异
#   仅来自“片内 fsum → 乘 n → 跨片 fsum → 除 N”的额外归约层级与至多
#   数轮更新传播。每个浮点运算相对误差 ≤ 0.5·eps，eps=2^-53≈2.22e-16；
#   本矩阵片数 ≤ 8、轮数 ≤ 4、常规学习率 ≤ 0.05（相消专用数据尺度大，
#   学习率降至 1e-6 以避免优化动力学放大舍入），归约深度有限，实测相对
#   偏差 ≤ 约 2.3e-15（约 20 个 eps）。
# * 取 RTOL=1e-10（约 4.5e6 eps）作为相对门、ATOL=1e-9 作为近零绝对门，
#   对合法归约顺序有数量级余量；而三类目标缺陷造成的偏差通常 ≥ 1e-3
#   （见变异自检表），门限与故障信号之间相隔 6 个数量级以上，不会漏报。
# ---------------------------------------------------------------------------
RTOL = 1e-10
ATOL = 1e-9

# 链式（Oracle 自行推演多轮）比对允许逐轮累积，放宽一个量级。
CHAIN_RTOL = 1e-9
CHAIN_ATOL = 1e-8

# Decimal 高精度参考 vs 生产 float：额外包含 binary64 输入表示与逐运算
# 舍入，按尺度给更宽的门，仅用于噪声底交叉验证，不作为主判定。
DECIMAL_RTOL = 1e-8
DECIMAL_ATOL = 1e-7

CLASS_NUMERIC = "NUMERIC"
CLASS_COVERAGE = "COVERAGE"
CLASS_IDENTITY = "IDENTITY"
CLASS_FLOW = "FLOW"

CLASS_LABELS = {
    CLASS_NUMERIC: "数值归约错误",
    CLASS_COVERAGE: "样本覆盖错误",
    CLASS_IDENTITY: "尝试身份错误",
    CLASS_FLOW: "流程/生命周期",
}


@dataclass
class Finding:
    klass: str
    code: str
    message: str
    scenario: str = ""
    run: str | None = None
    round: int | None = None
    shard: str | None = None
    seq: int | None = None
    field: str | None = None
    artifact: str | None = None
    actual: Any = None
    expected: Any = None
    diff: float | None = None
    tol: float | None = None

    def location(self) -> str:
        parts = [f"场景={self.scenario or '?'}"]
        if self.run:
            parts.append(f"运行={self.run}")
        if self.round is not None:
            parts.append(f"轮次={self.round}")
        if self.shard:
            parts.append(f"分片={self.shard}")
        if self.seq is not None:
            parts.append(f"事件序号={self.seq}")
        if self.field:
            parts.append(f"字段={self.field}")
        if self.artifact:
            parts.append(f"制品={self.artifact}")
        return " ".join(parts)

    def render(self) -> str:
        head = f"[{self.klass}/{self.code}] {self.message}"
        loc = f"    定位: {self.location()}"
        detail = ""
        if self.actual is not None or self.expected is not None:
            detail = (
                f"\n    实测={self.actual!r}\n    期望={self.expected!r}"
            )
            if self.diff is not None:
                detail += f"\n    偏差={self.diff:.3e} 容差={self.tol:.3e}"
        return head + "\n" + loc + detail


class Report:
    """收集一个运行（或一个场景组）的全部检查发现与统计。"""

    def __init__(self, name: str = "regression"):
        self.name = name
        self.findings: list[Finding] = []
        self.checks = 0
        self.rounds_compared = 0
        self.max_float_rel = 0.0
        self.max_float_abs = 0.0
        self.max_decimal_rel = 0.0
        self.max_decimal_abs = 0.0
        self.scenario_stats: list[dict[str, Any]] = []

    def check(self, condition: bool, finding: Finding) -> bool:
        self.checks += 1
        if not condition:
            self.findings.append(finding)
        return condition

    def pass_check(self) -> None:
        """记录一个通过的检查项（用于统计检查总数）。"""
        self.checks += 1

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_class(self, klass: str) -> list[Finding]:
        return [f for f in self.findings if f.klass == klass]

    def merge(self, other: "Report") -> None:
        self.findings.extend(other.findings)
        self.checks += other.checks
        self.rounds_compared += other.rounds_compared
        self.max_float_rel = max(self.max_float_rel, other.max_float_rel)
        self.max_float_abs = max(self.max_float_abs, other.max_float_abs)
        self.max_decimal_rel = max(self.max_decimal_rel, other.max_decimal_rel)
        self.max_decimal_abs = max(self.max_decimal_abs, other.max_decimal_abs)
        self.scenario_stats.extend(other.scenario_stats)

    def summary_lines(self) -> list[str]:
        counts = {k: len(self.by_class(k)) for k in CLASS_LABELS}
        return [
            f"检查项 {self.checks} · 逐轮对照 {self.rounds_compared} 轮",
            "发现分类: "
            + " ".join(f"{CLASS_LABELS[k]}={counts[k]}" for k in CLASS_LABELS),
            f"实测最大偏差(生产 vs 全量float Oracle): abs={self.max_float_abs:.3e} "
            f"rel={self.max_float_rel:.3e}",
            f"实测最大偏差(生产 vs Decimal高精度): abs={self.max_decimal_abs:.3e} "
            f"rel={self.max_decimal_rel:.3e}",
        ]


def within(actual: float, expected: float, rtol: float, atol: float) -> tuple[bool, float, float, float]:
    """容差判定，返回 (通过, 绝对差, 相对差, 该分量使用的门限)。"""
    abs_diff, rel_diff = oracle.scalar_errors(actual, expected)
    scale = max(abs(actual), abs(expected))
    tol = atol + rtol * scale
    return abs_diff <= tol, abs_diff, rel_diff, tol


# ---------------------------------------------------------------------------
# 数据集 / 状态取用辅助
# ---------------------------------------------------------------------------

def dataset_rows(overview: dict[str, Any], dataset_id: str, split: str) -> list[dict[str, Any]]:
    for ds in overview["datasets"]:
        if ds["id"] == dataset_id:
            return [dict(r) for r in ds["rows"] if r["split"] == split]
    raise KeyError(f"概览中找不到数据集 {dataset_id}")


def train_rows(overview: dict[str, Any], dataset_id: str) -> list[dict[str, Any]]:
    return dataset_rows(overview, dataset_id, "train")


def holdout_rows(overview: dict[str, Any], dataset_id: str) -> list[dict[str, Any]]:
    return dataset_rows(overview, dataset_id, "holdout")


def find_run(overview: dict[str, Any], run_id: str) -> dict[str, Any]:
    for run in overview["runs"]:
        if run["id"] == run_id:
            return run
    raise KeyError(f"概览中找不到运行 {run_id}")


# ---------------------------------------------------------------------------
# 单轮三件套核对：覆盖 → 片梯度 → 归约/更新（含链式 Oracle 逐轮对比）
# ---------------------------------------------------------------------------

def _record_vector(
    report: Report,
    klass: str,
    code: str,
    actual_vec: Sequence[float],
    expected_vec: Sequence[float],
    *,
    scenario: str,
    run: str,
    round: int,
    field: str,
    rtol: float,
    atol: float,
    shard: str | None = None,
    chain: bool = False,
) -> None:
    for j, (a, e) in enumerate(zip(actual_vec, expected_vec)):
        ok, abs_diff, rel_diff, tol = within(a, e, rtol, atol)
        report.max_float_abs = max(report.max_float_abs, abs_diff)
        report.max_float_rel = max(report.max_float_rel, rel_diff)
        report.check(
            ok,
            Finding(
                klass,
                code,
                f"{field}[{j}] 与独立全量 Oracle 不一致"
                + ("（链式多轮传播）" if chain else "（单轮一步对照）"),
                scenario=scenario,
                run=run,
                round=round,
                shard=shard,
                actual=a,
                expected=e,
                diff=abs_diff,
                tol=tol,
            ),
        )


def verify_committed_round(
    report: Report,
    *,
    scenario: str,
    run_id: str,
    overview: dict[str, Any],
    committed_run: dict[str, Any],
    round_no: int,
    chain_expected: dict[str, Any] | None,
    actual_start_model: dict[str, Any],
    rate: float,
) -> None:
    """核对一次 commit 响应中的历史轮次条目。

    ``committed_run`` 是 commit HTTP 响应（含 ``history``）；
    ``chain_expected`` 是 Oracle 链在该轮后的期望条目（可为 None，此时只做
    单轮一步核对）；``actual_start_model`` 是本轮开始时服务内的真实权重
    （上一轮 commit 的模型或建运行/制品模型）。
    """
    dataset_id = committed_run["plan"]["dataset"]
    rows = train_rows(overview, dataset_id)
    expected_ids = [r["id"] for r in rows]
    history = committed_run.get("history") or []
    entry = next((h for h in history if h["round"] == round_no), None)
    report.check(
        entry is not None,
        Finding(
            CLASS_FLOW, "HISTORY_MISSING_ROUND",
            "commit 响应历史中找不到对应轮次条目",
            scenario=scenario, run=run_id, round=round_no,
            actual=[h.get("round") for h in history], expected=round_no,
        ),
    )
    if entry is None:
        return
    report.rounds_compared += 1

    shards = entry.get("shards") or []

    # ---- 1) 样本覆盖：行身份多重集必须恰好等于训练集（每片覆盖一次） ----
    covered: list[str] = []
    shard_row_counts: dict[str, int] = {}
    for shard in shards:
        sid = shard.get("id")
        srows = shard.get("rows") or []
        covered.extend(srows)
        shard_row_counts[sid] = len(srows)
        report.check(
            shard.get("status") == "done",
            Finding(
                CLASS_COVERAGE, "SHARD_NOT_DONE",
                f"轮次条目内分片状态不是 done（{shard.get('status')}）",
                scenario=scenario, run=run_id, round=round_no, shard=sid,
                actual=shard.get("status"), expected="done",
            ),
        )
        result = shard.get("result") or {}
        report.check(
            result.get("n") == len(srows),
            Finding(
                CLASS_COVERAGE, "SHARD_N_MISMATCH",
                "分片提交记录的样本数 n 与分片行身份数不符（少算/多算行）",
                scenario=scenario, run=run_id, round=round_no, shard=sid,
                actual=result.get("n"), expected=len(srows),
            ),
        )

    missing = sorted(set(expected_ids) - set(covered))
    extra = sorted(set(covered) - set(expected_ids))
    counts: dict[str, int] = {}
    for rid in covered:
        counts[rid] = counts.get(rid, 0) + 1
    duplicated = sorted(rid for rid, c in counts.items() if c > 1)
    report.check(
        sorted(covered) == sorted(expected_ids) and len(covered) == len(expected_ids),
        Finding(
            CLASS_COVERAGE, "ROUND_COVERAGE_MISMATCH",
            "全轮分片行覆盖不是训练集恰好一次：存在缺行/多行/重复纳入",
            scenario=scenario, run=run_id, round=round_no,
            actual={"covered_count": len(covered), "missing": missing,
                    "extra": extra, "duplicated": duplicated},
            expected={"train_count": len(expected_ids), "ids": expected_ids},
        ),
    )
    # 归约记录的总 n 也必须等于训练行数（过期结果重复纳入会表现为 n 偏大）。
    grad = entry.get("gradient") or {}
    report.check(
        grad.get("n") == len(rows),
        Finding(
            CLASS_COVERAGE, "REDUCED_N_MISMATCH",
            "全轮归约样本数 n 与训练集行数不符（可能重复纳入过期/旧尝试结果）",
            scenario=scenario, run=run_id, round=round_no,
            actual=grad.get("n"), expected=len(rows),
        ),
    )

    # ---- 2) 逐片数值：用独立单片 Oracle 复算，偏差定位到具体分片 ----
    by_id = {r["id"]: r for r in rows}
    start_w = actual_start_model["weights"]
    start_b = actual_start_model["bias"]
    for shard in shards:
        sid = shard.get("id")
        srows = [by_id[rid] for rid in (shard.get("rows") or []) if rid in by_id]
        if len(srows) != len(shard.get("rows") or []):
            continue  # 覆盖错误已记录，避免 KeyError 噪声
        expected_shard = oracle.shard_gradient_float(srows, start_w, start_b)
        actual_result = shard.get("result") or {}
        _record_vector(
            report, CLASS_NUMERIC, "SHARD_GRADIENT_MISMATCH",
            actual_result.get("weight", []), expected_shard["weight"],
            scenario=scenario, run=run_id, round=round_no, shard=sid,
            field="shard.weight", rtol=RTOL, atol=ATOL,
        )
        for field, a, e in (
            ("shard.bias", actual_result.get("bias"), expected_shard["bias"]),
            ("shard.loss", actual_result.get("loss"), expected_shard["loss"]),
        ):
            ok, abs_diff, rel_diff, tol = within(a, e, RTOL, ATOL)
            report.max_float_abs = max(report.max_float_abs, abs_diff)
            report.max_float_rel = max(report.max_float_rel, rel_diff)
            report.check(ok, Finding(
                CLASS_NUMERIC, "SHARD_VALUE_MISMATCH",
                f"{field} 与独立单片 Oracle 不一致（片内平均梯度/损失写错）",
                scenario=scenario, run=run_id, round=round_no, shard=sid,
                actual=a, expected=e, diff=abs_diff, tol=tol,
            ))

    # ---- 3) 全轮一步对照：实际归约梯度 vs 全量不分片 Oracle（同一起点权重） ----
    expected_full = oracle.full_gradient_float(rows, start_w, start_b)
    _record_vector(
        report, CLASS_NUMERIC, "ROUND_GRADIENT_MISMATCH",
        grad.get("weight", []), expected_full["weight"],
        scenario=scenario, run=run_id, round=round_no,
        field="round.gradient.weight", rtol=RTOL, atol=ATOL,
    )
    for field, a, e in (
        ("round.gradient.bias", grad.get("bias"), expected_full["bias"]),
        ("round.gradient.loss", grad.get("loss"), expected_full["loss"]),
    ):
        ok, abs_diff, rel_diff, tol = within(a, e, RTOL, ATOL)
        report.max_float_abs = max(report.max_float_abs, abs_diff)
        report.max_float_rel = max(report.max_float_rel, rel_diff)
        report.check(ok, Finding(
            CLASS_NUMERIC, "ROUND_GRADIENT_SCALAR_MISMATCH",
            f"{field} 与独立全量 Oracle 不一致（样本数加权归约错误）",
            scenario=scenario, run=run_id, round=round_no,
            actual=a, expected=e, diff=abs_diff, tol=tol,
        ))

    expected_step_model = oracle.descend_float(actual_start_model, expected_full, rate)
    actual_model = entry.get("model") or {}
    _record_vector(
        report, CLASS_NUMERIC, "ROUND_MODEL_STEP_MISMATCH",
        actual_model.get("weights", []), expected_step_model["weights"],
        scenario=scenario, run=run_id, round=round_no,
        field="round.model.weights(one-step)", rtol=RTOL, atol=ATOL,
    )
    ok, abs_diff, rel_diff, tol = within(
        actual_model.get("bias"), expected_step_model["bias"], RTOL, ATOL
    )
    report.max_float_abs = max(report.max_float_abs, abs_diff)
    report.max_float_rel = max(report.max_float_rel, rel_diff)
    report.check(ok, Finding(
        CLASS_NUMERIC, "ROUND_MODEL_BIAS_STEP_MISMATCH",
        "更新后偏置与独立全轮更新不一致",
        scenario=scenario, run=run_id, round=round_no,
        actual=actual_model.get("bias"), expected=expected_step_model["bias"],
        diff=abs_diff, tol=tol,
    ))

    # ---- 4) 链式多轮对照：Oracle 独立推演到本轮的权重 vs 服务实际权重 ----
    if chain_expected is not None:
        chain_model = chain_expected["model"]
        _record_vector(
            report, CLASS_NUMERIC, "CHAIN_MODEL_MISMATCH",
            actual_model.get("weights", []), chain_model["weights"],
            scenario=scenario, run=run_id, round=round_no,
            field="chain.model.weights", rtol=CHAIN_RTOL, atol=CHAIN_ATOL, chain=True,
        )
        ok, abs_diff, rel_diff, tol = within(
            actual_model.get("bias"), chain_model["bias"], CHAIN_RTOL, CHAIN_ATOL
        )
        report.check(ok, Finding(
            CLASS_NUMERIC, "CHAIN_MODEL_BIAS_MISMATCH",
            "链式 Oracle 推演权重与真实 HTTP 流程逐轮不一致",
            scenario=scenario, run=run_id, round=round_no,
            actual=actual_model.get("bias"), expected=chain_model["bias"],
            diff=abs_diff, tol=tol,
        ))
        # Decimal 高精度交叉验证（噪声底）。
        # 链式 Decimal 由调用方预算并传入 chain_decimal；这里用一步 Decimal
        # 对照当前实际模型的尺度即可，详细标定在 runner 中汇总。

    return entry


def verify_decimal_chain(
    report: Report,
    *,
    scenario: str,
    run_id: str,
    overview: dict[str, Any],
    committed_run: dict[str, Any],
    decimal_trace: list[dict[str, Any]],
) -> None:
    """把每轮实际模型与 50 位 Decimal 链对照（宽门，仅作噪声底证据）。"""
    history = committed_run.get("history") or []
    for item in decimal_trace:
        r = item["round"]
        entry = next((h for h in history if h["round"] == r), None)
        if entry is None:
            continue
        actual_model = entry.get("model") or {}
        exp_w = [float(v) for v in item["model"]["weights"]]
        exp_b = float(item["model"]["bias"])
        for j, (a, e) in enumerate(zip(actual_model.get("weights", []), exp_w)):
            ok, abs_diff, rel_diff, tol = within(a, e, DECIMAL_RTOL, DECIMAL_ATOL)
            report.max_decimal_abs = max(report.max_decimal_abs, abs_diff)
            report.max_decimal_rel = max(report.max_decimal_rel, rel_diff)
            report.check(ok, Finding(
                CLASS_NUMERIC, "DECIMAL_CHAIN_MISMATCH",
                f"权重[{j}] 偏离 Decimal 高精度参考超出 float 噪声预算",
                scenario=scenario, run=run_id, round=r, field=f"weights[{j}]",
                actual=a, expected=e, diff=abs_diff, tol=tol,
            ))
        ok, abs_diff, rel_diff, tol = within(
            actual_model.get("bias"), exp_b, DECIMAL_RTOL, DECIMAL_ATOL
        )
        report.max_decimal_abs = max(report.max_decimal_abs, abs_diff)
        report.max_decimal_rel = max(report.max_decimal_rel, rel_diff)
        report.check(ok, Finding(
            CLASS_NUMERIC, "DECIMAL_BIAS_MISMATCH",
            "偏置偏离 Decimal 高精度参考超出 float 噪声预算",
            scenario=scenario, run=run_id, round=r,
            actual=actual_model.get("bias"), expected=exp_b, diff=abs_diff, tol=tol,
        ))


# ---------------------------------------------------------------------------
# 事件序列与身份审计
# ---------------------------------------------------------------------------

VALID_KINDS = {
    "created", "claimed", "expired", "submitted", "committed",
    "saved", "paused", "running",
}


def audit_event_stream(
    report: Report,
    *,
    scenario: str,
    overview: dict[str, Any],
    expected_runs: Sequence[str],
    expect_pause_resume: bool = False,
) -> None:
    """对全局事件流做序列/身份/序号审计。

    检查：序号连续从 1 开始；时钟单调不减；kind 词表合法；事件 run 均存在；
    每个 (run, shard) 的 claimed 尝试号单调 +1，且 submitted 尝试号等于
    最近一次 claimed；expired 后必有同片 attempt+1 的重领；committed 的
    n 与数据集行数一致；暂停/继续事件成对且时序正确。
    """
    events = overview.get("events") or []
    run_ids = {r["id"] for r in overview["runs"]}
    dataset_ids = {d["id"] for d in overview["datasets"]}

    # 序号连续性
    seqs = [e.get("seq") for e in events]
    report.check(
        seqs == list(range(1, len(events) + 1)),
        Finding(CLASS_IDENTITY, "EVENT_SEQ_GAP",
                "事件序号不是从 1 开始的连续序列（事件丢失/重复写入）",
                scenario=scenario, actual=seqs, expected=list(range(1, len(events) + 1))),
    )

    # 时钟单调
    clocks = [e.get("clock", 0) for e in events]
    nondecreasing = all(c2 >= c1 for c1, c2 in zip(clocks, clocks[1:]))
    report.check(
        nondecreasing,
        Finding(CLASS_IDENTITY, "EVENT_CLOCK_REWIND",
                "事件逻辑时钟出现回退", scenario=scenario, actual=clocks),
    )

    # 词表与运行归属
    for e in events:
        seq = e.get("seq")
        kind = e.get("kind")
        run = e.get("run")
        report.check(
            kind in VALID_KINDS,
            Finding(CLASS_IDENTITY, "EVENT_KIND_UNKNOWN",
                    f"未知事件类型 {kind!r}", scenario=scenario, seq=seq,
                    run=run, actual=kind, expected=sorted(VALID_KINDS)),
        )
        report.check(
            run in run_ids,
            Finding(CLASS_IDENTITY, "EVENT_RUN_UNKNOWN",
                    f"事件引用了概览中不存在的运行 {run!r}",
                    scenario=scenario, seq=seq, run=run),
        )

    # 按 (run, shard) 重建尝试轨迹
    # latest_claim[(run,shard)] = 最近 claimed 事件；expired 记录待重派。
    latest_claim: dict[tuple[str, str], dict[str, Any]] = {}
    expired_pending: dict[tuple[str, str], int] = {}
    pause_depth = 0
    pause_events: list[dict[str, Any]] = []
    for e in events:
        key = (e.get("run"), e.get("shard")) if e.get("shard") else None
        if e.get("kind") == "claimed" and key is not None:
            prev = latest_claim.get(key)
            attempt = e.get("attempt")
            if prev is not None:
                report.check(
                    attempt == prev.get("attempt", 0) + 1,
                    Finding(CLASS_IDENTITY, "ATTEMPT_NOT_INCREMENTED",
                            "同一分片重新领取时尝试号未在旧尝试基础上 +1",
                            scenario=scenario, run=e.get("run"),
                            shard=e.get("shard"), seq=e.get("seq"),
                            actual=attempt, expected=prev.get("attempt", 0) + 1),
                )
            else:
                report.check(
                    attempt == 1,
                    Finding(CLASS_IDENTITY, "FIRST_ATTEMPT_NOT_ONE",
                            "分片首次领取尝试号应为 1",
                            scenario=scenario, run=e.get("run"),
                            shard=e.get("shard"), seq=e.get("seq"),
                            actual=attempt, expected=1),
                )
            # 领取身份四元组完整
            for field_name in ("node", "deadline", "clock"):
                report.check(
                    e.get(field_name) is not None,
                    Finding(CLASS_IDENTITY, "CLAIM_IDENTITY_INCOMPLETE",
                            f"claimed 事件缺少 {field_name}",
                            scenario=scenario, run=e.get("run"),
                            shard=e.get("shard"), seq=e.get("seq")),
                )
            latest_claim[key] = e
            expired_pending.pop(key, None)
        elif e.get("kind") == "expired" and key is not None:
            claim = latest_claim.get(key)
            report.check(
                claim is not None and e.get("attempt") == claim.get("attempt")
                and e.get("node") == claim.get("node"),
                Finding(CLASS_IDENTITY, "EXPIRED_IDENTITY_MISMATCH",
                        "expired 事件的领取身份与最近 claimed 不一致",
                        scenario=scenario, run=e.get("run"),
                        shard=e.get("shard"), seq=e.get("seq"),
                        actual={k: e.get(k) for k in ("node", "attempt", "deadline")},
                        expected={k: claim.get(k) if claim else None
                                  for k in ("node", "attempt", "deadline")}),
            )
            expired_pending[key] = e.get("attempt")
        elif e.get("kind") == "submitted" and key is not None:
            claim = latest_claim.get(key)
            report.check(
                claim is not None and e.get("attempt") == claim.get("attempt"),
                Finding(CLASS_IDENTITY, "SUBMIT_ATTEMPT_STALE",
                        "submitted 事件的尝试号不是该分片最近有效领取的尝试号"
                        "（过期/旧尝试结果可能被纳入）",
                        scenario=scenario, run=e.get("run"),
                        shard=e.get("shard"), seq=e.get("seq"),
                        actual=e.get("attempt"),
                        expected=claim.get("attempt") if claim else None),
            )
            # 有过期记录但尚未重领就出现同尝试提交 → 身份错误
            report.check(
                expired_pending.get(key) is None
                or e.get("attempt") != expired_pending.get(key),
                Finding(CLASS_IDENTITY, "EXPIRED_ATTEMPT_SUBMITTED",
                        "已过期尝试在未重派的情况下产生了提交事件",
                        scenario=scenario, run=e.get("run"),
                        shard=e.get("shard"), seq=e.get("seq")),
            )
        elif e.get("kind") == "committed":
            run = find_run(overview, e["run"]) if e.get("run") in run_ids else None
            if run is not None:
                ds_id = run["plan"]["dataset"]
                n_train = len(train_rows(overview, ds_id)) if ds_id in dataset_ids else None
                report.check(
                    e.get("n") == n_train,
                    Finding(CLASS_COVERAGE, "COMMITTED_EVENT_N_MISMATCH",
                            "committed 事件记录的样本数与训练集行数不符",
                            scenario=scenario, run=e.get("run"),
                            round=e.get("round"), seq=e.get("seq"),
                            actual=e.get("n"), expected=n_train),
                )
        elif e.get("kind") in ("paused", "running"):
            pause_events.append(e)
            if e["kind"] == "paused":
                pause_depth += 1
            else:
                pause_depth -= 1
            report.check(
                pause_depth >= 0,
                Finding(CLASS_FLOW, "RESUME_WITHOUT_PAUSE",
                        "出现没有对应 pause 的 resume/running 事件",
                        scenario=scenario, run=e.get("run"), seq=e.get("seq")),
            )

    if expect_pause_resume:
        paused_runs = {e["run"] for e in pause_events if e["kind"] == "paused"}
        resumed_runs = {e["run"] for e in pause_events if e["kind"] == "running"}
        for rid in expected_runs:
            report.check(
                rid in paused_runs and rid in resumed_runs,
                Finding(CLASS_FLOW, "PAUSE_RESUME_MISSING",
                        "期望的暂停/继续事件对缺失",
                        scenario=scenario, run=rid,
                        actual={"paused": sorted(paused_runs),
                                "resumed": sorted(resumed_runs)},
                        expected=rid),
            )

    # 每个期望运行至少有 created 事件且其 parent 关系可在事件/状态中核对
    created_runs = {e.get("run") for e in events if e.get("kind") == "created"}
    for rid in expected_runs:
        report.check(
            rid in created_runs,
            Finding(CLASS_IDENTITY, "CREATED_EVENT_MISSING",
                    "期望运行缺少 created 事件", scenario=scenario, run=rid),
        )


def assert_rejected(
    report: Report,
    client: Any,
    *,
    scenario: str,
    code: str,
    action: str,
    payload: dict[str, Any],
    expect_substring: str | None = None,
    klass: str = CLASS_FLOW,
    loc_run: str | None = None,
    loc_round: int | None = None,
    loc_shard: str | None = None,
) -> bool:
    """执行一个“必须被拒绝”的调用并把结果记入报告；返回是否确实收到 400。

    ``payload`` 是发给 HTTP 动作的完整请求体；``loc_*`` 仅用于失败定位。
    """
    try:
        status, message = client.reject(action, **payload)
    except RuntimeError as exc:
        report.add(Finding(
            klass, code, f"预期 {action} 被拒绝但调用未得到 400：{exc}",
            scenario=scenario, run=loc_run, round=loc_round, shard=loc_shard,
            actual=str(exc), expected="HTTP 400",
        ))
        return False
    if expect_substring and expect_substring not in message:
        report.add(Finding(
            klass, code + "_MESSAGE",
            f"{action} 的拒绝文案未包含 {expect_substring!r}",
            scenario=scenario, run=loc_run, round=loc_round, shard=loc_shard,
            actual=message, expected=expect_substring,
        ))
    report.pass_check()
    return True
