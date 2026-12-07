# 梯舱 · 同步分片训练工作台

使用 Python 3.10+ 标准库、原生 HTML/CSS/JS。在本目录执行 `python3 -m berth`，浏览器打开 http://127.0.0.1:8767 。工作面可建立数值训练集、登记节点，领取分片，计算和提交梯度，推进逻辑时钟，完成训练轮次，登记制品、恢复训练并执行留出评估及预测。

状态写入 `berth-state.sqlite3`，可用环境变量 `BERTH_DB` 指定文件，使用 `BERTH_PORT` 修改端口。操作按事务串行化；工作节点为单机内的受控执行身份，计算为真实 CPU 数值运算。运行示例 `python3 -m examples.walk` 会启动独立临时状态完成整个训练。自动化测试套件暂缓。

## 节点排空与维护交接

节点级排空独立于运行级暂停：`POST /api/berth/drain`（body `{"node":"节点名","deadline":24,"note":"可选"}`，`deadline` 可省略）请求后排空该节点不再分配新片，在途领取仍可在自身租期内提交；到达 `deadline` 时钟时仍在途的领取按 `drain_released` 审计释放回待发，供其他节点接手。`POST /api/berth/drain_resume`（`{"node":"节点名"}`）取消排空并恢复接片，该场次截止时钟随即作废——取消后新领取属于下一次排空，不会被旧截止误伤。场次在所有在途领取消解后自动进入 `ready`，`GET /api/berth/overview` 的 `drains` 字段给出每场阻塞、剩余时钟、释放台账与 `maintenance_ready`；工作面「节点排空与维护」面板展示同一信息并提供恢复按钮。只读 `POST /api/berth/lease_check` 可核验领取身份。一般运行 `pause` 的语义（冻结整个运行与逻辑时钟）保持不变。

可复查的场景与交接证据：`python3 -m examples.drain_walk` 会在 `evidence/` 下生成三类边界场景（截止早于/晚于租约到期、截止前恰好提交）与严格按钟 10→12→13→15→重启→18→24 的两次维护交接（含 SQLite 库与逐场 JSON 证据，72 项断言）。复查界面可执行 `BERTH_DB=evidence/drain-handover.sqlite3 BERTH_PORT=8768 python3 -m berth`。
