#!/usr/bin/env python3
"""正式可执行入口：``python3 tests/run_regression.py [--no-mutation]``。

也可以从仓库根目录运行：``python3 -m tests.run_regression``。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 允许直接以脚本路径启动（此时 sys.path[0] 是 tests/ 而非仓库根）。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
