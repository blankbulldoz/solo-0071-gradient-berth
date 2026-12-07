"""unittest 形式的正式自动化验证入口。

运行方式（仓库根目录）::

    python3 -m unittest tests.test_regression -v

与 ``python3 tests/run_regression.py`` 共用同一套场景与判定，后者输出
分类报告并以退出码反映结果；本模块让套件也能被标准 unittest 发现。
"""

from __future__ import annotations

import unittest

from tests.runner import run_all


class BerthRegressionTests(unittest.TestCase):
    report = None
    result = None

    @classmethod
    def setUpClass(cls) -> None:
        # 一次性跑完整个矩阵 + 生命周期 + 变异自检；stdout 保留详细报告。
        cls.result = run_all(include_mutation=True, verbose=True)
        cls.report = cls.result.report

    def test_no_regression_findings(self) -> None:
        findings = self.report.findings
        if findings:
            lines = ["回归发现如下："]
            for finding in findings:
                lines.append(finding.render())
            self.fail("\n".join(lines))

    def test_mutation_self_check_detects_all_classes(self) -> None:
        missed = [m.mutant_id for m in self.result.mutations if not m.detected]
        self.assertEqual(
            missed, [],
            f"变异自检未检出以下缺陷变体（验证器区分能力失效）: {missed}",
        )

    def test_matrix_covers_required_axes(self) -> None:
        names = {s["name"] for s in self.result.matrix_stats}
        required_substrings = (
            "shard1",          # 片长=1（每片一行）
            "shard3",           # 非均匀片长
            "perm",             # 领取/完成顺序打乱
            "redispatch",       # 租期重派
            "cancel",           # 数值相消 / 单行尾片大项
            "capacity",         # 节点容量改变领取顺序
        )
        for token in required_substrings:
            self.assertTrue(
                any(token in name for name in names),
                f"矩阵缺少覆盖轴 {token!r} 的场景；已有: {sorted(names)}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
