# 梯舱数值可复现性复算材料

不改任何生产代码（`berth/` 零改动），只读调用生产函数，对比三种归约策略在不同
分片大小下的单轮误差、连续轮轨迹、制品身份与留出预测。

## 运行

```bash
python3 -I experiments/repro_study.py
# 产物：experiments/repro_report.json
```

## 策略定义

| 策略 | 片内 | 片间 | 每片传输 |
|---|---|---|---|
| A 现状（片内平均再加权） | `2*fsum(e*x)/n_k`（gradient.py:9） | `fsum(mean_k*n_k)/N`（reduction.py:9） | d+3 个 float |
| B 直接样本累加 | `fsum(e*x)` 部分和（不除） | `2*fsum(部分和)/N` 一次归一 | d+3 个 float |
| C 双浮点补偿 | Neumaier 得 (hi,lo) | `fsum(全部 hi,lo)` 后一次归一 | 2d+5 个 float |
| D 精确基准 | Fraction 任意精度（仅离线，不满足 O(d) 传输约束） | 同左 | — |

B/C/D 在脚本内离线实现；A 原样调用生产 `gradient.compute` + `reduction.aggregate`。
分片用生产 `shards.split`，更新用生产 `update.descend`，预测用生产 `model.predict`，
制品 id 用生产 `identity.fingerprint`（payload 结构与 `artifacts.py:10-11` 一致）。

## 数据集（均在 validation.py 边界内：|x|,|y|≤1e6，特征≤20，行 2..1000）

主数据集 12 训练行 + 2 留出行，3 特征：

- `y = s_i*(1e6-0.5) + k_i*2^-17`，`s` 前 6 行 +1 后 6 行 -1，`k` 和为 0
  → Σy=0 在存储浮点值上**精确**成立，bias 与 g1 数学真值严格为 0（强对消探针）
- f1 = 999999.999999（满尾数，乘积占满 53 位）
- f2 = 999992.5+u（半整数对照列），f3 = m·1e-3（与 f1 差 9 个数量级 → 谱病态，
  trace(2XᵀX/N) ≈ 4e12，学习率被压到 η=2e-13，η·trace≈0.8）
- k 的选取避免相反数配对：初版 k 含 `d_j=-d_i` 配对时 `y_j=-y_i` 精确成立，
  所有舍入误差确定性对消，三策略输出完全相同——**对称性会掩盖归约差异**
- 该组 k 在 shard_size=5、7 各触发一次 ÷n×n 往返失败（见报告 roundtrip_probe）

良性对照集：低动态范围、无对消，用于展示"同一容差在另一种输入下结论相反"。

## 报告要点（repro_report.json）

- `single_round_main`：9 个 shard_size × 3 策略的梯度、相对 Fraction 精确值的误差
- `roundtrip_probe`：数据集中实际发生的 ÷n_k×n_k 往返失败（片和、n、误差、ulp）
- `power2_equiv`：片大小全为 2 的幂时 A 与 B 位级一致（÷2^k 无损）
- `multi_round`：100 轮轨迹，跨配置权重差（线性累积 ~8.2e-19/轮）、与精确轨迹偏差
- `artifacts`：9 配置 7 个不同制品 id；位级相同模型仅改 plan.shard_size → 3 个不同 id
- `tolerance_main/benign`：同一容差按分片分别判定，A/B 在 rel_5e-10 下
  于 size 5、6 翻 FAIL（flips=2），C 全分片通过；良性集全部通过
