# 梯舱 · 同步分片训练工作台

使用 Python 3.10+ 标准库、原生 HTML/CSS/JS。在本目录执行 `python3 -m berth`，浏览器打开 http://127.0.0.1:8767 。工作面可建立数值训练集、登记节点，领取分片，计算和提交梯度，推进逻辑时钟，完成训练轮次，登记制品、恢复训练并执行留出评估及预测。

状态写入 `berth-state.sqlite3`，可用环境变量 `BERTH_DB` 指定文件，使用 `BERTH_PORT` 修改端口。操作按事务串行化；工作节点为单机内的受控执行身份，计算为真实 CPU 数值运算。运行示例 `python3 -m examples.walk` 会启动独立临时状态完成整个训练。自动化测试套件暂缓。

## 逐样本梯度裁剪（O1）

建立运行（`POST /api/berth/run`）时可选传入 `clip_norm`（单样本梯度范数上限，正值；缺省或 0 表示不裁剪，旧计划结果与此前完全一致）与 `evidence_limit`（裁剪证据明细行数预算，1–1000；缺省保存全部）。裁剪把每个样本的权重梯度与偏置梯度拼接为**同一个向量**计算范数，按 `g' = g·min(1, C/‖g‖)` 缩放后，再对全部训练样本等权平均得到全轮更新；片长只改变分片边界，不改变裁剪后的全轮结果。`clip_norm` 也兼容 `max_norm`、`grad_clip` 等别名及嵌套 `clipping: {clip_norm, evidence_limit}` 配置；策略随计划进入制品，并在恢复运行中保留。

每轮提交屏障后，轮次历史与状态快照的 `clip_evidence` 中保存证据：`clipped_count`（裁剪行数）、`norm_before`/`norm_after`（全部样本裁剪前后范数范围）、`clipped_norm_before`/`clipped_norm_after`（被裁剪行的范围）、预算内按裁剪前范数降序保留的 `rows`（含可追溯样本 `id`、所属 `shard`、前后范数、缩放系数与是否裁剪），以及该轮固定权重 `base_model` 和未裁剪/裁剪后梯度。预算截断只影响明细行数，不影响汇总计数与范围。

对任意指定样本（含未进入证据明细的行）可用 `POST /api/berth/clip_recompute`（别名 `recompute_clip`、`clip_inspect` 等）复算该轮实际裁剪：body 为 `{"run":"R0001","round":1,"sample":"big"}`，`round` 缺省取最近完成轮，`sample` 也接受 `sample_id`/`row`/`id`。

对照与全链路验证：`python3 -m examples.clip_compare` 以相同五个样本（含一个范数约 447、方向与其余样本相反的主导行）比较片长 2 与 5 的更新，核对证据预算=2 与=1、暂停期间禁领/禁推时钟、暂停恢复、轮次制品、制品恢复续训到完成以及 SQLite 重启快照。回归测试：`python3 -m unittest discover -s tests -v`。
