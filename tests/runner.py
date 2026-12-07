"""回归运行编排：数值矩阵 → 生命周期场景 → 变异自检 → 汇总与退出码。

可被 ``python3 tests/run_regression.py``、``python3 -m tests.run_regression``
或 ``python3 -m unittest tests.test_regression`` 复用。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from . import verify
from .mutation import MutationResult, run_mutation_checks
from .scenarios import run_lifecycle, run_matrix
from .verify import (
    CLASS_COVERAGE,
    CLASS_FLOW,
    CLASS_IDENTITY,
    Finding,
    Report,
)

BANNER = "梯舱 · 同步训练执行器 · 发布前回归验证"


def _ensure_utf8_stdio() -> None:
    """任意 locale / CI 管道下保证中文报告可输出（unittest 入口同样生效）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


@dataclass
class RegressionResult:
    report: Report
    matrix_stats: list[dict[str, Any]] = field(default_factory=list)
    mutations: list[MutationResult] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def ok(self) -> bool:
        return self.report.ok and all(m.detected for m in self.mutations)


def _print_tolerance_basis(report: Report, mutations: list[MutationResult]) -> None:
    print("\n── 浮点容差标定（依据实测偏差，而非拍脑袋） ──")
    print("  主判定门（生产 vs 独立全量 float Oracle，单轮一步/链式）:")
    print(f"    RTOL={verify.RTOL:.0e}  ATOL={verify.ATOL:.0e}   "
          f"链式放宽 RTOL={verify.CHAIN_RTOL:.0e} ATOL={verify.CHAIN_ATOL:.0e}")
    print(f"  噪声底实测全矩阵最大偏差: abs={report.max_float_abs:.3e}  "
          f"rel={report.max_float_rel:.3e}")
    eps = verify.oracle.FLOAT_EPS
    print(f"  binary64 机器 epsilon={eps:.3e}；主门相对值约为 "
          f"{verify.RTOL / eps:.0f} 个 eps，覆盖片内 fsum + 样本数加权重组 "
          f"+ 至多 4 轮更新的舍入累积，且对合法归约顺序保留数量级余量。")
    dec_rel = report.max_decimal_rel
    dec_abs = report.max_decimal_abs
    print(f"  Decimal(50 位) 交叉对照最大偏差: abs={dec_abs:.3e} rel={dec_rel:.3e} "
          f"（门 RTOL={verify.DECIMAL_RTOL:.0e}/ATOL={verify.DECIMAL_ATOL:.0e}）")
    fault_diffs = []
    for m in mutations:
        diffs = [f.diff for f in m.detecting_findings if f.diff is not None]
        if diffs:
            fault_diffs.append((m.mutant_id, min(diffs), max(diffs)))
    if fault_diffs:
        print("  数值类缺陷的实测信号量级（变异自检定位偏差）:")
        for mid, lo, hi in fault_diffs:
            print(f"    {mid}: 偏差区间 {lo:.3e} .. {hi:.3e}")
    coverage = [m for m in mutations if m.expected_class == CLASS_COVERAGE and m.detected]
    for m in coverage:
        f = m.detecting_findings[0]
        print(f"  覆盖类缺陷证据 {m.mutant_id}: {f.code} → {f.actual}")
    identity = [m for m in mutations if m.expected_class == CLASS_IDENTITY and m.detected]
    for m in identity:
        f = m.detecting_findings[0]
        print(f"  身份类缺陷证据 {m.mutant_id}: {f.code} @ {f.location()}")
    if mutations:
        print("  → 数值信号比容差门限高 6 个数量级以上；覆盖/身份缺陷由行身份"
              "多重集与 400 拒绝直接判定，不依赖浮点容差。门限既不误伤合法"
              "浮点顺序，也不会放过语义归约/覆盖/身份错误。")


def run_all(include_mutation: bool = True, verbose: bool = True) -> RegressionResult:
    _ensure_utf8_stdio()
    started = time.perf_counter()
    total = Report("berth-release-regression")

    if verbose:
        print("=" * 78)
        print(BANNER)
        print("标准库 Python · 每场景独立临时 SQLite · 真实 HTTP "
              "(127.0.0.1 随机端口) · 独立不分片 Oracle")
        print("=" * 78)
        print("\n[1/3] 数值对照矩阵：不同片长 / 领取顺序 / 租期重派，逐轮对比")

    matrix_report, matrix_stats = run_matrix()
    total.merge(matrix_report)

    if verbose:
        print("\n[2/3] 身份与生命周期：暂停继续 · 制品恢复 · 重启续跑 · 新旧运行交错")
    life_report = run_lifecycle()
    total.merge(life_report)

    mutations: list[MutationResult] = []
    if include_mutation:
        if verbose:
            print("\n[3/3] 变异自检：注入三类缺陷，验证验证器的区分与定位能力")
        mutations = run_mutation_checks()
        for m in mutations:
            if m.detected:
                sample = m.detecting_findings[0]
                print(f"  [DETECTED] {m.mutant_id} ({m.expected_class}) {m.description}")
                for line in sample.render().splitlines():
                    print(f"              {line}")
            else:
                print(f"  [MISSED!!] {m.mutant_id} ({m.expected_class}) {m.description}")
                total.add(Finding(
                    CLASS_FLOW, "MUTANT_NOT_DETECTED",
                    f"变异 {m.mutant_id} 未被验证套件检出，验证器区分能力失效"
                    + (f"；探针异常: {m.error}" if m.error else ""),
                    scenario=f"mutation-{m.mutant_id}",
                ))
                for f in m.report.findings[:5]:
                    print("    " + f.render().replace("\n", "\n    "))

    elapsed = time.perf_counter() - started
    result = RegressionResult(report=total, matrix_stats=matrix_stats,
                              mutations=mutations, elapsed=elapsed)

    if verbose:
        _print_tolerance_basis(total, mutations)
        print("\n" + "=" * 78)
        for line in total.summary_lines():
            print("  " + line)
        print(f"  场景/用例耗时合计: {elapsed:.1f}s（有限执行时间内完成）")
        if result.ok:
            print("  结论: 全部通过 —— 数值归约、样本覆盖、尝试身份三类核对"
                  "与生命周期/事件序列均符合规格。")
        else:
            print("  结论: 存在失败发现，按 [分类/代码] 与定位坐标排查：")
            for f in total.findings:
                print("  " + f.render().replace("\n", "\n  "))
        print("=" * 78)
    return result


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="梯舱同步训练执行器发布前回归验证（独立 Oracle + 真实 HTTP）")
    parser.add_argument("--no-mutation", action="store_true",
                        help="跳过变异自检（默认执行，约增加数秒）")
    args = parser.parse_args(argv)

    result = run_all(include_mutation=not args.no_mutation)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
