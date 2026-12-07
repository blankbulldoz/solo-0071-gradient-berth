# 梯舱 · 同步分片训练工作台

使用 Python 3.10+ 标准库、原生 HTML/CSS/JS。在本目录执行 `python3 -m berth`，浏览器打开 http://127.0.0.1:8767 。工作面可建立数值训练集、登记节点，领取分片，计算和提交梯度，推进逻辑时钟，完成训练轮次，登记制品、恢复训练并执行留出评估及预测。

状态写入 `berth-state.sqlite3`，可用环境变量 `BERTH_DB` 指定文件，使用 `BERTH_PORT` 修改端口。操作按事务串行化；工作节点为单机内的受控执行身份，计算为真实 CPU 数值运算。运行示例 `python3 -m examples.walk` 会启动独立临时状态完成整个训练。自动化测试套件暂缓。

## 跨输入契约热启动（D4）

传感器版本更换字段顺序/单位或线性合成字段时，可用旧制品 + 新数据集 + 线性契约把模型热启动到新特征坐标：

- 分析：`POST /api/berth/contract_plan`（只读，返回精确迁移权重/偏置、可复算推导、配对核验与候选近似）
- 决策执行：`POST /api/berth/warmstart`（`decision=plan|exact|drop|fit|reject`，带 `tolerance` 留出误差上限闸门）

详见 [CONTRACT_WARMSTART.md](CONTRACT_WARMSTART.md)；四情形验证：`python3 -m examples.contract`，库级断言：`python3 -m tests.test_contract`。
