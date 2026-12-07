"""真实 HTTP 流程驱动：在随机端口启动完整 ``berth`` 服务并通过 HTTP 调用。

与 ``examples/walk.py`` 一样使用标准库 ``http.server`` + ``urllib``，
但把“调用 / 预期拒绝 / 读取概览”封装成可重复使用的客户端，供回归矩阵、
生命周期场景和变异自检共用。每个 :class:`Harness` 拥有独立临时 SQLite 文件
与独立服务线程，场景之间互不污染。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from berth.server import handler_for
from berth.storage import Store


class HttpError(RuntimeError):
    """HTTP 非 200 响应；``status`` 为状态码，``body`` 为解析后的错误对象。"""

    def __init__(self, status: int, body: Any):
        self.status = status
        self.body = body
        message = body.get("error") if isinstance(body, dict) else str(body)
        super().__init__(f"HTTP {status}: {message}")


class Client:
    """对单个 berth HTTP 服务的薄封装。"""

    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/") + "/api/berth/"

    def call(self, action: str, **payload: Any) -> Any:
        url = self.base + action
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {"error": raw}
            raise HttpError(exc.code, body) from exc

    def overview(self) -> dict[str, Any]:
        request = urllib.request.Request(self.base + "overview", method="GET")
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)

    def reject(self, action: str, **payload: Any) -> tuple[int, str]:
        """断言该操作必须被领域层拒绝（HTTP 400），返回 (状态码, 错误文案)。

        调用方负责把“意外成功 / 非 400”记为验证发现；本方法只抛出
        :class:`AssertionError` 风格的 :class:`UnexpectedSuccess`。
        """
        try:
            self.call(action, **payload)
        except HttpError as exc:
            if exc.status == 400:
                return exc.status, str(exc.body.get("error", ""))
            raise RuntimeError(f"预期 400 拒绝，实际 HTTP {exc.status}: {exc.body}") from exc
        raise RuntimeError(f"预期 {action} 被拒绝，但操作成功: {payload}")


class _CaptureStderr(io.TextIOBase):
    """收集服务线程的访问日志，失败时可随报告输出，避免污染验证报告。"""

    def __init__(self) -> None:
        super().__init__()
        self._buffer = io.StringIO()

    def write(self, text: str) -> int:
        if text:
            self._buffer.write(text)
        return len(text)

    def flush(self) -> None:  # pragma: no cover - 兼容接口
        self._buffer.flush()

    def text(self) -> str:
        return self._buffer.getvalue()


class Harness:
    """一个临时目录 + 一个 SQLite 库 + 一个真实 HTTP 服务。"""

    def __init__(self, label: str = "case", db_path: str | os.PathLike | None = None):
        self.label = label
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="berth-reg-")
            db_path = Path(self._tmpdir.name) / f"{label}.sqlite3"
        self.db_path = str(db_path)
        self.stderr_capture = _CaptureStderr()
        self._stderr_ctx = contextlib.redirect_stderr(self.stderr_capture)
        self._stderr_ctx.__enter__()
        self.httpd = ThreadingHTTPServer(
            ("127.0.0.1", 0), handler_for(Store(self.db_path))
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, name=f"berth-{label}", daemon=True
        )
        self.thread.start()
        self.client = Client(f"http://127.0.0.1:{self.port}")

    def restart(self) -> Client:
        """关闭当前 HTTP 服务并在**同一 SQLite 文件**上重启，返回新客户端。

        用于验证“重启继续最近已提交状态”。
        """
        self.close_server()
        self.httpd = ThreadingHTTPServer(
            ("127.0.0.1", 0), handler_for(Store(self.db_path))
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, name=f"berth-{self.label}-restart", daemon=True
        )
        self.thread.start()
        self.client = Client(f"http://127.0.0.1:{self.port}")
        return self.client

    def close_server(self) -> None:
        if getattr(self, "httpd", None) is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join(timeout=5)
            self.httpd = None  # type: ignore[assignment]

    def close(self) -> None:
        try:
            self.close_server()
        finally:
            self._stderr_ctx.__exit__(None, None, None)
            if self._tmpdir is not None:
                self._tmpdir.cleanup()

    def db_state_json(self) -> str:
        """直接读取 SQLite 中保存的完整快照（诊断用）。"""
        with sqlite3.connect(self.db_path) as db:
            return db.execute("SELECT state FROM berth WHERE id=1").fetchone()[0]


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def ensure_repo_on_path() -> None:
    """允许以 ``python3 tests/run_regression.py`` 直接启动时导入 berth。"""
    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
