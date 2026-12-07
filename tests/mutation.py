"""变异自检：用受控缺陷副本证明验证器能区分三类错误并定位。

做法：把真实 ``berth`` 包复制到临时目录，对副本施加**最小的、对应某一类
故障的源码变异**，以独立模块名在进程内启动真实 HTTP 服务（同样的
HTTP 栈 + SQLite），然后复用 :mod:`tests.scenarios` 的同一套驱动与核对
逻辑跑探针。若验证报告中没有出现预期分类的发现，说明验证器本身没有
区分能力，回归运行判失败。

三个变异分别对应发布回归要抓的三类问题：

* ``M-NUMERIC`` 把 ``reduction.aggregate`` 的样本数加权改为等片平均
  （片长不均时“平均梯度写错”）→ 必须报 ``NUMERIC`` 且定位到轮次；
* ``M-COVERAGE`` 让 ``shards.split`` 丢掉最后一个训练行（尾片少行/
  尾片消失）→ 必须报 ``COVERAGE`` 且定位到轮次/缺失身份；
* ``M-IDENTITY`` 让 ``leases.current`` 忽略尝试号校验（重派后旧尝试
  仍可交回，过期结果可能被纳入）→ 身份探针必须报 ``IDENTITY`` 且
  定位到运行/分片/尝试。
"""

from __future__ import annotations

import contextlib
import importlib.util
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import scenarios
from .client import Client, _CaptureStderr
from .verify import (
    CLASS_COVERAGE,
    CLASS_IDENTITY,
    CLASS_NUMERIC,
    Finding,
    Report,
    assert_rejected,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# 补丁锚点均为“变异包内相对文件名 + 原文 + 变异文”；每个变异体使用唯一
# 包名（berth_mut_<id>），避免 sys.modules 中残留的 berth_mut.* 子模块
# 被后续变异体错误复用。
NUMERIC_PATCH = (
    "reduction.py",
    """    return {'n':n,'weight':[math.fsum(p['weight'][j]*p['n'] for p in parts)/n for j in range(len(parts[0]['weight']))],'bias':math.fsum(p['bias']*p['n'] for p in parts)/n,'loss':math.fsum(p['loss']*p['n'] for p in parts)/n}""",
    """    return {'n':n,'weight':[math.fsum(p['weight'][j] for p in parts)/len(parts) for j in range(len(parts[0]['weight']))],'bias':math.fsum(p['bias'] for p in parts)/len(parts),'loss':math.fsum(p['loss']*p['n'] for p in parts)/n}""",
)

COVERAGE_PATCH = (
    "shards.py",
    "    rows = partition(data,'train')\n",
    "    rows = partition(data,'train')[:-1]  # MUTANT: 尾片丢行\n",
)

IDENTITY_PATCH = (
    "leases.py",
    "    require(lease['node']==body['node'] and lease['attempt']==body['attempt'] and lease['deadline']>state['clock'],'领取身份或期限无效')",
    "    require(lease['node']==body['node'],'MUTANT: 忽略尝试号与期限')",
)


@dataclass
class MutationResult:
    mutant_id: str
    expected_class: str
    description: str
    detected: bool
    report: Report
    detecting_findings: list[Finding] = field(default_factory=list)
    error: str | None = None


def _apply_patch(root: Path, rel_path: str, old: str, new: str) -> None:
    target = root / rel_path
    text = target.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"变异锚点在 {rel_path} 中出现 {count} 次（期望 1），拒绝盲目打补丁")
    target.write_text(text.replace(old, new), encoding="utf-8")


def _load_mutant_package(copy_root: Path, pkg_name: str):
    pkg_dir = copy_root / pkg_name
    init_file = pkg_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name, init_file, submodule_search_locations=[str(pkg_dir)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


class MutantServer:
    """在进程内运行一个变异包的真实 HTTP 服务（访问日志静默收集）。"""

    def __init__(self, mutant_module: Any, db_path: Path):
        import importlib

        self._stderr_capture = _CaptureStderr()
        self._stderr_ctx = contextlib.redirect_stderr(self._stderr_capture)
        self._stderr_ctx.__enter__()
        try:
            server_mod = importlib.import_module(f"{mutant_module.__name__}.server")
            storage_mod = importlib.import_module(f"{mutant_module.__name__}.storage")
            self.httpd = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                server_mod.handler_for(storage_mod.Store(str(db_path))),
            )
        except BaseException:
            self._stderr_ctx.__exit__(*sys.exc_info())
            raise
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, name="mutant-http", daemon=True)
        self.thread.start()
        self.client = Client(f"http://127.0.0.1:{self.port}")

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        self._stderr_ctx.__exit__(None, None, None)


def _numeric_coverage_probe(client: Client, rep: Report, scenario: str,
                            dataset_key: str, shard_size: int, rounds: int) -> None:
    """通用数值/覆盖探针：复用矩阵 Case 驱动（真实 HTTP 全流程 + 全套核对）。"""
    spec_factory = scenarios.DATASETS[dataset_key]
    case = scenarios.Case(
        name=scenario, dataset=spec_factory, shard_size=shard_size,
        rounds=rounds, rate=0.05, strategy="sequential",
        nodes=[("n1", 1000)],
    )
    scenarios.run_case_against_client(client, rep, case, label=scenario)


def _identity_probe(client: Client, rep: Report, scenario: str) -> None:
    """身份探针：过期重派后，用旧尝试号交回在途新领取，正确实现必须 400。

    对正确代码，探针继续完成整轮并做数值对照（作为探针自身的正向控制）；
    对身份变异体，旧尝试会被接受，:func:`assert_rejected` 记录 IDENTITY
    发现后探针提前结束——变异自检只要求该发现出现。
    """
    spec = scenarios.ds_canonical5()
    ds_id = scenarios.register_dataset(client, spec)
    scenarios.register_nodes(client, [("n1", 1000)])
    rows = scenarios.train_rows(client.overview(), ds_id)
    run = client.call("run", dataset=ds_id, rounds=1, rate=0.05, shard_size=2)
    rid = run["id"]

    first = client.call("claim", run=rid, node="n1", ttl=1)
    assert first["id"] == "1.1" and first["attempt"] == 1
    client.call("advance", steps=1)  # deadline=1 <= clock=1 → 过期
    retry = client.call("claim", run=rid, node="n1", ttl=100)
    assert retry["id"] == "1.1" and retry["attempt"] == 2

    rejected = assert_rejected(
        rep, client, scenario=scenario, code="MUTANT_STALE_ATTEMPT_ACCEPTED",
        action="submit", klass=CLASS_IDENTITY,
        payload={"run": rid, "node": "n1", "shard": "1.1", "attempt": 1},
        loc_run=rid, loc_round=1, loc_shard="1.1",
    )
    if not rejected:
        # 变异体已放行旧尝试并可能把分片置为 done；检测目的已达成。
        return

    # 正确路径：新尝试交回，完成剩余分片，屏障并做 Oracle 对照
    scenarios.submit_claim(client, rid, retry)
    committed = scenarios.drive_sequential_round(client, rep, scenario, rid, "n1", 1)
    chain = scenarios.oracle.float_chain(rows, run["model"], 0.05, 1)
    scenarios.verify_committed_round(
        rep, scenario=scenario, run_id=rid, overview=client.overview(),
        committed_run=committed, round_no=1, chain_expected=chain[0],
        actual_start_model=run["model"], rate=0.05,
    )
    scenarios.audit_event_stream(
        rep, scenario=scenario, overview=client.overview(), expected_runs=[rid])


def run_mutation_checks() -> list[MutationResult]:
    """运行三个变异体并返回检测结果。"""
    results: list[MutationResult] = []
    mutants = [
        ("M-NUMERIC", CLASS_NUMERIC,
         "归约改为等片平均（片长 2,2,1 加权被破坏）",
         NUMERIC_PATCH,
         lambda c, r, s: _numeric_coverage_probe(c, r, s, "canonical5", 2, 2),
         {CLASS_NUMERIC}),
        ("M-COVERAGE", CLASS_COVERAGE,
         "分片切分丢弃最后一行（5 行 → 4 行，尾片消失）",
         COVERAGE_PATCH,
         lambda c, r, s: _numeric_coverage_probe(c, r, s, "canonical5", 2, 1),
         {CLASS_COVERAGE}),
        ("M-IDENTITY", CLASS_IDENTITY,
         "领取校验忽略尝试号（重派后旧尝试可交回）",
         IDENTITY_PATCH,
         _identity_probe,
         {CLASS_IDENTITY}),
    ]

    for index, (mutant_id, expected_class, description, patch_spec, probe,
                wanted_classes) in enumerate(mutants):
        # 每个变异体使用唯一包名，彻底隔离 sys.modules 中的子模块缓存。
        pkg_name = f"berth_mut_{index}"
        workdir = Path(tempfile.mkdtemp(prefix=f"berth-mut-{mutant_id.lower()}-"))
        copy_root = workdir / "root"
        try:
            shutil.copytree(REPO_ROOT / "berth", copy_root / pkg_name)
            filename, old, new = patch_spec
            _apply_patch(copy_root / pkg_name, filename, old, new)

            mut_module = _load_mutant_package(copy_root, pkg_name)
            db_path = workdir / "mutant.sqlite3"
            server = MutantServer(mut_module, db_path)
            rep = Report(f"mutation-{mutant_id}")
            error = None
            try:
                probe(server.client, rep, f"mutant-{mutant_id}")
            except Exception as exc:  # 探针自身崩溃也记录为变异行为证据
                error = f"{type(exc).__name__}: {exc}"
                rep.add(Finding(
                    expected_class, "MUTANT_PROBE_ERROR",
                    f"变异体上的探针触发异常：{error}",
                    scenario=f"mutant-{mutant_id}", actual=error,
                ))
            finally:
                server.close()

            detecting = [f for f in rep.findings if f.klass in wanted_classes]
            detected = bool(detecting)
            results.append(MutationResult(
                mutant_id=mutant_id, expected_class=expected_class,
                description=description, detected=detected, report=rep,
                detecting_findings=detecting, error=error,
            ))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
            # 变异包名唯一，正常不会再被引用；仍显式清理其全部子模块。
            for name in list(sys.modules):
                if name == pkg_name or name.startswith(pkg_name + "."):
                    sys.modules.pop(name, None)

    return results
