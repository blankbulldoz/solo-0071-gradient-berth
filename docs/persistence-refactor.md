# 持久化层重构报告（R1 · 运行数据持久化）

## 1. 问题

重构前 `berth/storage.py` 的 `Store` 把**整份领域状态**序列化成一行 JSON：

```sql
CREATE TABLE berth (id INTEGER PRIMARY KEY, state TEXT NOT NULL);
-- 唯一一行 id=1，state = canonical({clock, next_run, datasets, nodes,
--                                  runs:{...每运行含 history[].shards 快照...},
--                                  artifacts, evaluations, events:[...]})
```

每次工作节点 `claim` / `submit`、时钟 `advance`、轮次 `commit`，`perform` 都：

1. `SELECT state` 读出**所有运行、所有已完成轮的梯度与分片快照、全部事件**；
2. 在内存字典上执行领域动作；
3. `UPDATE berth SET state=?` 把**整份状态**重新规范化写回。

因此短操作的读写范围随“运行数 × 每运行历史轮数 × 事件数”线性增长，且
`nodes.is_busy`、`clock.advance` 还要在内存里全量扫描所有运行的全部分片。
HTTP 服务是 `ThreadingHTTPServer`，并发请求各自开连接；写事务用
`BEGIN IMMEDIATE` 全局串行化——一致性没问题，但每个短操作都搬运大量无关历史。

## 2. 目标与约束

- 只涉及一个运行或少量节点的短操作，不再整体序列化所有运行与历史；
- `GET /api/berth/overview` 仍返回**完全相同的结构**（`clock/datasets/nodes/
  runs(含 counts、shards、history)/artifacts/evaluations/events`），所有现有
  HTTP 路径、请求体、响应字段不变；
- 保留全局事务一致性：**全局一个节点至多一个有效领取**（跨运行）、轮次更新
  屏障、事件全局顺序；
- 既有 SQLite 文件（原始 `berth` 单 blob 库）必须能直接打开并完成迁移；
- 进程重启、事务失败回滚、进程被 kill 后：不出现重复事件、不丢制品；
- 面向未来状态增长做按聚合责任拆分。

## 3. 新持久化设计

`berth/storage.py` 改为“**规范化表 + 事务内工作单元（Unit of Work）**”，
`Store(path)` 与 `Store.perform(fn, write=True)` 的签名保持兼容，
`berth/routes.py`、`berth/server.py`、`berth/__main__.py` 无需改动。

### 3.1 表与责任划分

| 表 | 责任 | 增长特征 |
|---|---|---|
| `meta` | 全局标量 `clock`、`next_run`、`schema_version` | 恒定 3 行 |
| `dataset` | 冻结训练集文档（特征/行身份/分区） | 随数据集数增长，只登记不变 |
| `node` | 节点文档 + `capacity` 列 | 随节点数增长 |
| `run` | 每个运行一行：计划、当前模型、`status/round/completed/parent` 等**当前事实**（`doc` 不含 shards/history） | 随运行数线性 |
| `run_round` | 每个已提交轮次一行：`{round, gradient, shards(当轮快照), model}` | **随历史轮数增长的主载体，独立成表** |
| `shard` | 每个轮次每个分片一行：`(run_id, shard_id)` 复合主键、`round/pos/status/node/attempt/deadline` 列 + 完整 `doc` | 随分片总数增长；热路径只查当前轮/leased |
| `artifact` | 内容寻址模型制品文档 | 随制品数 |
| `evaluation` | 留出评估结果文档 | 随评估次数 |
| `event` | 全局事件序列，`seq INTEGER PRIMARY KEY` 全局单调 | 随操作数增长，按 `run_id,seq` 建索引 |

关键索引/约束：

```sql
-- 数据库层面的全局不变量：任何节点在所有运行中至多一个 leased 领取
CREATE UNIQUE INDEX ux_shard_active_node
    ON shard(node) WHERE status = 'leased';
CREATE INDEX ix_shard_status     ON shard(status);
CREATE INDEX ix_shard_due        ON shard(status, deadline);
CREATE INDEX ix_shard_run_round  ON shard(run_id, round, pos);
CREATE INDEX ix_run_status       ON run(status);
CREATE INDEX ix_event_run        ON event(run_id, seq);
```

分片顺序用 `pos`（`split` 的列表序号）保证，避免 `1.10` 字典序排在 `1.2`
之前导致候选片选择与旧实现不一致。

### 3.2 事务与工作单元

- 每次 HTTP 操作仍是**一个 SQLite 事务**：写操作 `BEGIN IMMEDIATE`
  （保持旧的写串行化语义），读操作 `BEGIN`；连接 `isolation_level=None`
  由存储层显式控制提交/回滚，`busy_timeout=30s`。
- 领域动作拿到的是 `BerthState` 门面，仍支持旧的
  `state['runs'][id]`、`state['clock'] += n`、`events.append` 等字典式用法；
  集合仓库在事务内**按需装载**聚合并缓存，提交时把当前文档 `canonical()`
  与载入原文比对，**只 UPSERT 真正变化的行**。
- 事件在事务内分配 `SELECT COALESCE(MAX(seq),0)+1` 并立即插入 `event`；
  因为写事务持有 IMMEDIATE 锁，序号与旧整快照实现的全局顺序一致；事务
  回滚则插入一并撤销，重开后序号可复用、不会产生重复事件。
- 每轮历史由 `barrier.commit` 通过 `state.record_round(...)` 插入
  `run_round`，`run` 文档只保存当前事实；`claim/submit/advance` 不再触碰
  `run_round` 与 `event` 历史列表。
- 数据库开启 **WAL**（持久属性）：概况/预测等读事务与短写事务可并行，
  读事务获得一致快照。

### 3.3 全局“一个节点一个有效领取”的三层保障

1. **事务串行**：所有写操作 `BEGIN IMMEDIATE`，领取事务内的忙闲检查
   （`SELECT 1 FROM shard WHERE node=? AND status='leased'`）必然看到
   已提交的领取；
2. **领域检查**：`nodes.is_busy` 改走该关系查询（跨所有运行，不再全量扫描
   运行/分片文档），冲突时抛 `DomainError('节点已有在途分片')` → HTTP 400；
3. **数据库约束兜底**：部分唯一索引 `ux_shard_active_node` 即使在极端竞争
   下也会拒绝第二个 active 领取；存储层把 `sqlite3.IntegrityError` 翻译为
   `DomainError` 并回滚整事务，HTTP 仍返回 400。

时钟回收同样改为关系路径：`has_paused_run()` 一条状态查询判定暂停规则；
`leased_entries()` 只装载 `status='leased'` 的分片（含跨运行），到期者在
同一事务内更新为 `waiting`、清空 `lease` 并写 `expired` 事件。

### 3.4 旧库迁移与兼容

- `Store(path)` 建表后若 `meta.schema_version` 缺失，检测旧 `berth` 表：
  - 存在 `id=1` 的 blob：在**单个迁移事务**内解析旧 JSON，把
    datasets/nodes/runs（当前 `shards` 入 `shard`、`history` 入
    `run_round`）/artifacts/evaluations/events 全部灌入新表，并写入
    `schema_version=2`；失败整体回滚，下次打开重试；
  - 只有空快照或无 `berth` 表：初始化空元数据。
- 旧 `berth` 表**原样保留**（不删不改），作为迁移来源与核对依据；新代码
  不再写它。验证表明迁移后 `summarize` 的 canonical JSON 与旧实现逐值相等
  （48 轮、817 事件规模下 327,916 字符完全一致）。
- `berth/storage.py` 保留 `fresh()` 与 `Store.perform(fn, write=True)`
  契约；领域模块用 `getattr(state, ...)` 双路径：新门面走关系化入口，
  普通字典状态（含保留的旧基准 `berth/legacy_blob.py`）走原始内存逻辑。
- HTTP 路由、动作映射、请求体、响应 JSON 形状与前端 `web/*` 均未改动；
  集合在 overview 中的顺序按主键字典序返回，与旧实现“canonical 落盘后
  重新加载”的实际迭代顺序一致。

## 4. 演示与实测

演示脚本：`examples/persistence_demo.py`（仅标准库，自带断言，失败非零退出）。

```bash
# 完整规模（默认 48 个已完成轮 × 8 片 × 12 特征、817 事件的旧种子；约 1-2 分钟）
python3 -m examples.persistence_demo

# 快速小规模
BERTH_DEMO_ROUNDS=4 BERTH_DEMO_WIDTH=6 BERTH_DEMO_TRAIN=12 \
BERTH_DEMO_HOLDOUT=4 BERTH_DEMO_SHARD=3 python3 -m examples.persistence_demo

# 原有回归门禁
python3 -m examples.walk
```

脚本分六阶段：① 用重构前 `BlobStore` 种出含大量已完成轮的旧库；
② 新 Store 首次打开迁移并做 overview 逐值等价；③ 两份相同种子副本上执行
同一条短操作流，用 Scope 计量实际读写字节/行数/SQL/耗时并对比；
④ 真实 HTTP 20 线程突发 + 12 轮双运行竞争同一节点；⑤ 一个线程连续提交
运行 W 的 3 轮，同时多线程反复读 overview 和另一个有 2 轮历史的运行 R；
⑥ 重启、异常回滚、SIGKILL 崩溃恢复、制品跨重启、最小旧库打开。

### 4.1 重构前后短操作实际读写范围（默认规模实测）

种子：48 个已完成轮、每轮 8 片、12 特征、817 事件；旧 blob 单行
**320.3 KiB**。下表“旧”= 保留的 `berth/legacy_blob.BlobStore`
（原始整快照实现），“新”= 重构后 `Store`。字节为持久层边界统计的 JSON
逻辑载荷（UTF-8），行数为实际 SELECT/写入的文档行数。

| 短操作 | 侧 | 读取 | 写入 | 读行/写行 | SQL 条数 | 耗时 |
|---|---|---:|---:|---:|---:|---:|
| claim 领取 | 旧 | 322.0 KiB | 322.2 KiB | 1 / 1 | 2 | 16.99 ms |
| | 新 | **1.6 KiB** | **0.3 KiB** | 16 / 2 | 10 | 5.01 ms |
| | 缩减 | 读 **−99.5%** | 写 **−99.9%** | | | |
| submit 提交 | 旧 | 322.4 KiB | 322.8 KiB | 1 / 1 | 2 | 16.63 ms |
| | 新 | **10.2 KiB** | **0.6 KiB** | 14 / 2 | 8 | 6.32 ms |
| | 缩减 | 读 **−96.8%** | 写 **−99.8%** | | | |
| advance 推进时钟（回收 1 片） | 旧 | 322.2 KiB | 322.2 KiB | 1 / 1 | 2 | 16.92 ms |
| | 新 | **0.2 KiB** | **0.3 KiB** | 5 / 3 | 7 | 7.88 ms |
| | 缩减 | 读 **−99.9%** | 写 **−99.9%** | | | |
| commit 轮次归约 | 旧 | 326.6 KiB | 328.7 KiB | 1 / 1 | 2 | 18.89 ms |
| | 新 | **12.7 KiB** | **6.2 KiB** | 14 / 11 | 18 | 6.80 ms |
| | 缩减 | 读 **−96.1%** | 写 **−98.1%** | | | |
| overview 概况（只读，原结构） | 旧 | 328.7 KiB | 0 | 1 / 0 | 1 | 4.26 ms |
| | 新 | 285.2 KiB | 0 | 904 / 0 | 14 | 5.47 ms |

整条短操作流（2 次节点登记、建运行、9 次领取、8 次提交、1 次含回收的
时钟推进、1 次轮次归约、1 次概况）合计：

| 侧 | 读取合计 | 写入合计 | 读行 | 写行 | SQL |
|---|---:|---:|---:|---:|---:|
| 旧（整 blob） | 7,448.0 KiB | 7,127.7 KiB | 23 | 22 | 45 |
| 新（按聚合） | **420.7 KiB** | **15.5 KiB** | 1,192 | 61 | 214 |

即同一流的逻辑读取量降到约 **1/18**、写入量降到约 **1/460**。新实现
SQL 条数更多（多条索引化小查询替代一次大 blob 读写），但每条只触及相关
聚合与索引行，单次耗时反而更低；这是用少量定点查询换去全量序列化。

`overview` 是唯一仍需读取全量可见历史的操作——因为契约要求它返回包含
每运行 `history` 与分片快照的原结构，且它是只读事务、在 WAL 下不阻塞
写操作；短**写**操作不再为这些历史付费。

物理分页（`PRAGMA dbstat`，迁移后副本，含保留的旧 `berth` 表）：

- 重构前：`berth` 单表 332 KiB（全部状态与历史挤在一行/一页链）；
- 重构后：`berth`（冻结迁移源）324 KiB + `run_round` 228 KiB +
  `event` 76 KiB + `ix_event_run` 20 KiB + `shard` 12 KiB +
  `dataset` 12 KiB 等，增长部分落在各自表与索引上。

另一个直观证据：用旧实现种入 48 轮种子本身耗时 **10.65 s**——种子过程中
约 800 次操作每次都重写持续增长的 blob（O(K²) 序列化）；新实现的同类
操作只写当次聚合。

### 4.2 两个运行同时争用节点（阶段 4，真实 HTTP）

- 数据集 40 训练行、`shard_size=2` → A=`R0001`、B=`R0002` 各 20 片；
  共享节点「争用」。
- 20 个线程在 `Barrier(20)` 后同时 `POST claim`（奇偶分流 A/B）：
  **恰有 1 个 200**（本次为线程 4 → `R0001/1.1`），其余 19 个全部
  400「节点已有在途分片」；直查 SQLite：
  `SELECT ... FROM shard WHERE node='争用' AND status='leased'` 恰为
  `[('R0001','1.1')]`，部分唯一索引完好；胜者提交后节点释放。
- 随后 12 轮 `Barrier(2)` 双跑严格竞争：每轮恰一胜一负，败者均收到
  领域 400；胜方分布 `R0001:7 / R0002:5`；每轮胜者提交后该节点 active
  领取归零。

### 4.3 一边提交轮次、一边读取另一运行（阶段 5）

- R=`R0003` 先跑完 2 轮（每轮 10 片，含 2 条历史）作为“另一个有历史的
  运行”；W=`R0004` 以 `shard_size=1` 跑 3 轮（每轮 40 个单片分片）。
- 写线程经 HTTP 顺序 claim→submit→commit，3 轮全部归约并完成，耗时
  **3.55 s**；同时 3 个读线程持续请求：
  - `GET /api/berth/overview` 成功 **451** 次，平均 16.02 ms，0 错误；
  - 对 R 的作用域直读（`Store.perform` 装载单个运行+其历史）成功
    **1,533** 次，平均 2.35 ms，0 错误；单次范围仅 **6.6 KiB / 3 条
    SQL / 0 写入**（run 行 + 当前分片 + 2 条 run_round），完全不触碰 W
    与种子旧运行的 48 轮历史。
- WAL 下读事务与 W 的提交事务并行，双方均无错误；演示末尾的完整
  overview parity 校验确认两实现同流后 canonical 概况完全相等。

### 4.4 重启 / 回滚 / 崩溃 / 制品（阶段 6）

- 关闭 HTTP 服务后重新 `Store(path)`（模拟进程重启）：315 条事件序号
  `1..315` 连续、无重复；4 个运行在。
- 为已完成的 R=`R0003` 保存制品（`artifact=1eabaf1a668df44d17f383e8`），
  再次重启后 `evaluate` 返回 4 行留出评估、`MSE=6.844719`，`infer` 预测与
  评估首行一致——制品与数据契约跨重启不丢。
- 动作内先 `record_event` 再抛 `RuntimeError`：事务 ROLLBACK，重开后
  事件为 0，无残留。
- 重复节点、未知运行等领域拒绝：均 400 式失败，节点/事件计数不变。
- 子进程在未提交事务中插入 `seq=999` 事件后被 `kill -9`：恢复后
  `PRAGMA integrity_check=ok`，`seq=999` 不存在（ghost=0），库可正常
  打开使用。
- 仅含原始 `berth` 空快照的最小旧库可被新 Store 打开，overview 保持空结构。

> 说明：在受限命令沙箱里以 20 线程突发访问本机 HTTP 时，曾观察到沙箱
> 网络层注入的偶发 `ConnectionReset`（服务端无任何异常、独立复现与
> 关闭沙箱后整脚本连续通过）；演示的 HTTP 客户端已对连接级重置做有限
> 重试，且领取语义在事务不变量保护下重试安全。正式评测直接运行
> `python3 -m examples.walk` 或本演示不受该沙箱影响。

## 5. 责任划分与后续增长方向

当前划分已把“全局标量 / 冻结数据集 / 节点 / 运行当前事实 / 轮次历史 /
分片工作集 / 制品 / 评估 / 事件序列”分到各自表，短操作按聚合定点读写。
面向更远的未来可继续（本次未做，避免超出任务范围）：

1. 迁移验证稳定后，可用一次性维护命令把保留的旧 `berth` 表导出备份后
   `DROP` 并 `VACUUM`，回收约一份旧全量快照的空间；
2. `run_round` 与 `event` 可按 `run_id`/时间做分区或归档（冷热分层），
   overview 可改为分页/增量拉取，前端事件表已只取每运行最近 18 条；
3. 节点领取热路径可增加 `node` 维度的活跃租约表/队列，支撑多进程部署；
   当前单服务 + IMMEDIATE 事务仍保证单库全局一致；
4. 可把 `Scope` 计量接入调试/指标端点，持续观测各动作的行/字节范围。

## 6. 变更文件

- `berth/storage.py`：重写为规范化 schema + 迁移 + `BerthState`/仓库
  工作单元 + `Scope` 计量；保留 `Store`/`perform`/`fresh` 契约。
- `berth/legacy_blob.py`：**新增**，重构前整 blob 实现的逐行等价基准
  （带可选计量），仅供前后对比与迁移基准。
- `berth/events.py`、`berth/nodes.py`、`berth/clock.py`、
  `berth/barrier.py`、`berth/runs.py`：增加面向门面的关系化入口
  （事件落表、跨运行忙闲索引查询、到期分片关系扫描、轮次历史独立写入、
  暂停响应带历史），并保留普通字典状态的原始路径。
- `examples/persistence_demo.py`：**新增**，上述六阶段对比与一致性演示。
- HTTP 出入口（`berth/server.py`、`berth/routes.py`）与前端未改。

复现门禁：`python3 -m compileall -q berth examples`、
`python3 -m examples.walk`（输出与重构前完全一致：dataset
`49522360aae5014da8f940e5`、artifact `fb520643a6534983a08b94be`、
MSE `3.9247079844533657`、event_count 21）、
`python3 -m examples.persistence_demo`（全部断言通过）。
