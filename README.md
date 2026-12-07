# 梯舱 · 同步分片训练工作台

使用 Python 3.10+ 标准库、原生 HTML/CSS/JS。在本目录执行 `python3 -m berth`，浏览器打开 http://127.0.0.1:8767 。工作面可建立数值训练集、登记节点，领取分片，计算和提交梯度，推进逻辑时钟，完成训练轮次，登记制品、恢复训练并执行留出评估及预测。

状态写入 `berth-state.sqlite3`，可用环境变量 `BERTH_DB` 指定文件，使用 `BERTH_PORT` 修改端口。操作按事务串行化；工作节点为单机内的受控执行身份，计算为真实 CPU 数值运算。运行示例 `python3 -m examples.walk` 会启动独立临时状态完成整个训练。自动化测试套件暂缓。

## 分叉对照试验（可归因实验）

在固定模型制品上派生两个独立分支（各自学习率、片长、目标轮数），两支都是普通训练运行，经同一套 claim/submit/commit 真实入口推进，状态与制品各自保留、血缘指向共同起点。新增 API：

- `POST /api/berth/fork`：`{artifact, name, branches:[{key,label,rate,shard_size,added_rounds|rounds}, …]}`，必须恰好两支；
- `POST /api/berth/fork_check`：`{fork, at（分叉后新增轮数=相同训练样本遍历数）, material, min_drop:0.02, bootstrap_draws}`；先校验双方遍历配齐（未配齐返回 `paired:false` 与中文原因），再在轮边界保存双方检查点制品、对同一批设备留出材料评估，并输出设备级配对差、配对 t CI、设备自助 CI、精确符号/Wilcoxon 检验与业务门槛判定；
- `POST /api/berth/fork_report`：读取已持久化的配对报告。

行契约扩展了可选 `device`（设备身份）与 `material`（留出材料批次）；评估可用 `material` 只评某一份清单，结果逐行带回设备。**设备是独立判断单位**（同一设备连续 8 行一起复核），128 行只构成 16 个设备配对观察；三个同遍历检查点是重复查看，用于稳定性而非增加样本数。

一键复现完整场景（两份 16 设备×8 行材料：一份改善遍布、一份平均改善相同但集中于少数设备；MSE 相同逐行差异巨大的标定批；不同片长公平对照；额外预算续训；普通恢复与 walk 回归；32 项断言）：

```bash
python3 -m examples.fork_lab            # 约 30 秒，产出 fork_lab/FORK_HANDOFF.md 与 fork_lab/fork-evidence.json
python3 -m unittest discover -s tests   # 分叉/统计/契约回归（10 项）
```

材料原件在 `fork_lab/materials/material_{spread,concentrated,tie-probe}.json`，运行状态库保留在 `fork_lab/state/fork-lab.sqlite3`（每次复现重置）。
