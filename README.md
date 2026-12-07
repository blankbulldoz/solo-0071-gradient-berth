# 梯舱 · 同步分片训练工作台

使用 Python 3.10+ 标准库、原生 HTML/CSS/JS。在本目录执行 `python3 -m berth`，浏览器打开 http://127.0.0.1:8767 。工作面可建立数值训练集、登记节点，领取分片，计算和提交梯度，推进逻辑时钟，完成训练轮次，登记制品、恢复训练并执行留出评估及预测。

状态写入 `berth-state.sqlite3`，可用环境变量 `BERTH_DB` 指定文件，使用 `BERTH_PORT` 修改端口。操作按事务串行化；工作节点为单机内的受控执行身份，计算为真实 CPU 数值运算。运行示例 `python3 -m examples.walk` 会启动独立临时状态完成整个训练。

## 发布前自动化回归验证

`tests/` 提供正式的可重复回归套件（仅标准库，约 12 秒跑完，退出码反映结果）：

```bash
python3 tests/run_regression.py            # 完整：数值矩阵 + 生命周期 + 变异自检
python3 -m tests.run_regression           # 等价模块入口
python3 -m unittest tests.test_regression -v
python3 tests/run_regression.py --no-mutation   # 跳过变异自检，约 10 秒
```

套件对每个场景启动真实 HTTP 服务（独立临时 SQLite、随机端口），用**独立的不分片全轮 Oracle**（float64 `fsum` 链 + 50 位 Decimal 交叉参考）逐轮比对真实 HTTP 流程的梯度、归约与权重更新，覆盖：

- 不同片长（`shard_size=1/2/3/4/5`，含 `[2,2,1]`、`[3,3,1]` 等尾片仅一行的非均匀切分）；
- 领取顺序（顺序、多节点预领后任意排列提交、节点容量把领取顺序改写为尾片优先）；
- 租期重派（短 TTL 过期 → 旧尝试 400 → attempt+1 重领 → 新尝试提交）；
- 数值相消（大尺度正负项跨片重组相消、单行尾片携带大项的样本数加权折叠）；
- 暂停/继续、轮次边界制品与内容寻址、制品恢复建新运行、SQLite 同库重启续跑、新旧运行交错的身份与全局事件序列；
- 留出评估/固定预测与 Oracle 的一致性、制品血统与不可变。

失败按 `NUMERIC`（数值归约）/ `COVERAGE`（样本覆盖）/ `IDENTITY`（尝试身份）/ `FLOW`（生命周期）分类，每条发现带场景、运行、轮次、分片、事件序号与实测/期望/容差，可直接定位。内置变异自检会注入“等片平均归约”“尾片丢行”“忽略尝试号”三个缺陷副本，验证套件必须分别检出对应类别；容差 `RTOL=1e-10/ATOL=1e-9` 的依据与实测噪声标定见 `tests/README.md`。

生产示例 `python3 -m examples.walk` 保持不变，仍是端到端冒烟示例；详细设计与覆盖矩阵见 `tests/README.md`。
