# 跨输入契约模型热启动（D4 · 输入契约）

传感器版本切换时，训练集可能改变字段顺序、计量单位，或把若干旧字段由另外几列
线性合成（含常数偏移）。本入口让操作者用**旧制品 + 新数据集 + 旧特征到新特征
的线性关系**，把旧模型热启动为绑定新数据身份的新制品，并在关系不完整时提供
可审计的近似决策与留出误差上限闸门。

实现位于 `berth/contract.py`，HTTP 动作：

- `POST /api/berth/contract_plan`：只读分析，返回迁移方案、覆盖情况、配对核验
  与候选近似（不写状态）。
- `POST /api/berth/warmstart`：执行入口，`decision` 取 `plan | exact | drop |
  fit | reject`（别名 `contract_warmstart` 同效）。

工作面右侧「执行操作」下拉新增 **跨契约热启动 · 分析** 与 **跨契约热启动 ·
执行决策** 两个表单；分析后切换到执行表单会自动带出旧制品、新数据集、关系与
推荐决策。

## 契约方向与精确迁移

关系方向固定为「旧特征由新特征线性合成」：

```
old_j = c_j + Σ_k A[j][k] · new_k          （c_j 为常数偏移）
```

旧制品模型为 `y = b + Σ_j w_j · old_j`，代入即得新坐标下的精确模型：

```
w'_k = Σ_j w_j · A[j][k]
b'   = b + Σ_j w_j · c_j
```

因此以下情形都是同一代数的特例，可**精确保持**旧制品预测：

| 情形 | 契约形态 | 验证 |
| --- | --- | --- |
| 特征重排 | 置换矩阵（按特征名映射，与列位置无关） | `examples/contract.py` S1 |
| 单位变换 | 对角缩放；摄氏度↔华氏度这类带偏移换算用 `c≠0` | S2 |
| 多个旧列共用一个新列 | A 的多行在同一新列上非零，新模型宽度收窄 | S3 |

关系的写法（`relations` 列表，每项）：

```json
{
  "old": "温度C",
  "offset": -17.77777777777778,
  "terms": [{"new": "温度F", "coef": 0.5555555555555556}]
}
```

也接受单关系简写 `{"old": "温度C", "new": "温度F", "coef": 5/9, "offset": -160/9}`、
`coeffs` 字典，或字面矩阵 `{"matrix": [[...]], "offsets": [...]}`（行对齐旧
特征顺序、列对齐新特征顺序）。

## 分析结果包含什么

`contract_plan` 返回：

- `coverage.complete` 与 `coverage.covered / missing`：每个旧特征是否有契约；
  缺失项给出旧特征名、旧权重与表达式 `w_j * 旧特征「name」`，明确说明该旧
  贡献无法在新坐标中确定（存在多种新坐标解释）。
- `transfer.exact_model / mapped_model`：迁移后的权重与偏置；
  `transfer.derivation_steps` 给出每个新权重由哪些 `(旧权重 × 系数)` 相加
  而成，`bias_derivation` 列出每个常数偏移项 `w_j·c_j`——即**可复算依据**。
- `pairs` 与 `verification.relation_residual`：按样本行身份 `id` 配对新旧
  行，逐旧特征核验契约残差。
- 每个候选的 `preservation`（配对行上候选预测与**旧制品预测**之差的
  n/MSE/MAE/max_abs，按新数据集 train/holdout 分组）与 `target_mse`（对新
  数据集目标 y 的误差）。
- `cap`：操作者给定的上限口径（`mse`=配对留出预测差 MSE，默认；
  `max_abs`；`target_mse`=新留出目标 MSE）与限值。

## 不完整契约下的两个近似解释

1. `drop`（零贡献丢弃）：只迁移已覆盖部分 `M0`，缺失旧贡献按 0 处理。
2. `fit`（配对训练最小二乘补全）：在**配对训练行**上拟合
   `t_i = old_pred_i − M0(x_new_i)`（即缺失贡献总量）为新特征的仿射函数
   （标准库正规方程 + 部分主元高斯消元，秩亏损时岭兜底并标记），把补全
   系数加回 `M0`。是否可信由**配对留出行**实测误差裁决——当缺失通道与新列
   的仿射关系稳定但训练/留出分布不同时，补全能跨分布精确恢复；若新列不含
   缺失通道信息，留出误差会暴露近似不可接受。

## 操作者决策与上限闸门

`warmstart` 的 `decision`：

- `plan`（或缺省）：只返回分析；
- `exact`：仅当契约完整；否则 400 拒绝并提示改用近似或拒绝；
- `drop` / `fit`：使用对应候选；请求带 `tolerance` 时，服务按 `cap_metric`
  复核所选候选的留出实测值，**超过上限即抛领域错误（HTTP 400），不创建
  制品**，错误信息含实测值、上限与可选路径；
- `reject`：不创建制品，向 `state['contract_decisions']` 追加审计记录并写
  `contract_rejected` 事件（含理由、各候选上限状态）。

接受后创建的制品：

- `kind = "contract-warmstart"`，`dataset` 为**新数据集指纹**，`plan.dataset`
  同样指向新数据集，`round = 0`（新契约上的初始轮次）；
- 内嵌 `contract`、`coverage`、`derivation`、核验指标与本次 `cap/decision`，
  并以 `source_artifact` 指回旧制品；制品 id 为完整内容指纹，相同请求幂等；
- 写 `warmstarted` 事件与 `contract_decisions` 接受记录。

后续训练直接走既有 `POST /api/berth/restore`（恢复训练）传入新制品 id：
建立的新运行固定使用新数据集与新特征宽度，从迁移权重开始；既有
`evaluate` / `infer` 对新制品自动使用新数据集特征顺序。**旧制品不被修改**，
其 `evaluate` / `infer` 与原数据集绑定关系保持不变。

## 验证

```bash
python3 -m compileall -q berth examples tests
python3 -m examples.walk          # 既有同步训练全流程回归
python3 -m examples.contract      # 四情形 HTTP 端到端验证（含断言与证据 JSON）
python3 -m tests.test_contract    # 46 项库级断言（数学、闸门、校验、绑定）
```

`examples/contract.py` 在一次性临时状态中启动真实服务并完整训练旧制品，覆盖：

- **S1 特征重排**：20 个配对行留出最大偏差 `< 1e-9`，权重按新列序置换，
  新制品恢复运行完成 2 轮且绑定新数据集；
- **S2 单位变换+偏移**：摄氏度/华氏度与 kg/lb，偏置精确等于
  `b_old + w_C·(-160/9)`，并证明忽略偏移会造成显著偏差；
- **S3 多旧列共用一新列**：新模型宽度 1，`w_q = 2w_甲 + 3w_乙`，偏置合并
  `+w_甲·1 − 2w_乙`，宽度 1 上恢复训练成功；
- **S4 缺关系 + 训练/留出分布不同**：
  - S4a 新列与缺失通道无关、留出漂移整体平移到 15~18：`drop` 与 `fit` 的
    留出 MSE 均约 3e3，在 `tolerance=0.01` 下两次执行均被 400 闸门拒绝，
    操作者 `reject` 留痕且无新制品，旧制品继续评估/推理；
  - S4b 新列恰为缺失通道的仿射新单位（`drift_old = 2.5·drift_new + 3`）：
    `fit` 在 `tolerance=1e-6` 下测得留出最大偏差约 `4e-13` 被显式接受，
    补全权重/偏置符合 `w_drift_new = 2.5·w_drift`、
    `b = b_old + 3·w_drift`，后继运行绑定新数据完成。
