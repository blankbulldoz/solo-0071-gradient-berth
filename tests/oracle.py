"""独立的不分片全轮数值参考（Oracle）。

本模块刻意不导入 ``berth.gradient / reduction / update / model`` 中的任何
数值实现，只依据 PROJECT_SPEC 的领域定义，从**全量训练行**直接计算一轮的
梯度与权重更新，作为真实 HTTP 分片流程的对照基准。

提供两条参考链：

* :func:`float_chain` —— Python ``float``（IEEE-754 binary64）+ ``math.fsum``，
  但在全部行上做**单次**归约。被测生产路径是“每片先求片内均值（各自
  ``fsum``）→ 再按样本数加权重组 → 单次更新”，两者数学相同、归约分组不同，
  因此差值只来自浮点结合顺序与舍入，适合做逐轮紧容差比对。
* :func:`decimal_chain` —— 50 位十进制精度的高置信参考，输入按 HTTP JSON
  线上传输的最短十进制字面量解释，用于刻画 binary64 表示与逐运算舍入的
  噪声底，为容差阈值提供量化依据。

所有函数都是纯函数，不接触网络、数据库或服务状态。
"""

from __future__ import annotations

import copy
import math
from decimal import Decimal, getcontext
from typing import Any, Sequence

getcontext().prec = 60

FLOAT_EPS = 2.0 ** -53  # binary64 机器 epsilon ≈ 2.220446049250313e-16


# ---------------------------------------------------------------------------
# float64 参考：与生产同精度，但归约结构独立（全量单次）
# ---------------------------------------------------------------------------

def predict_float(weights: Sequence[float], bias: float, x: Sequence[float]) -> float:
    """全量参考的预测：bias + fsum(w_j * x_j)，语义与 berth.model.predict 相同。"""
    return bias + math.fsum(w * v for w, v in zip(weights, x))


def full_gradient_float(
    rows: Sequence[dict[str, Any]],
    weights: Sequence[float],
    bias: float,
) -> dict[str, Any]:
    """对全部训练行一次性计算样本数平均梯度（不分片、不加权重组）。"""
    errors = [predict_float(weights, bias, r["x"]) - r["y"] for r in rows]
    n = len(rows)
    width = len(weights)
    weight_grad = [
        2.0 * math.fsum(e * r["x"][j] for e, r in zip(errors, rows)) / n
        for j in range(width)
    ]
    bias_grad = 2.0 * math.fsum(errors) / n
    loss = math.fsum(e * e for e in errors) / n
    return {"n": n, "weight": weight_grad, "bias": bias_grad, "loss": loss}


def shard_gradient_float(
    rows: Sequence[dict[str, Any]],
    weights: Sequence[float],
    bias: float,
) -> dict[str, Any]:
    """单片参考梯度；``rows`` 即该分片覆盖的行（顺序按分片记录）。

    与 :func:`full_gradient_float` 同公式，但调用方传入的是单个分片的行，
    用于把偏差定位到具体 ``run/round/shard``。
    """
    return full_gradient_float(rows, weights, bias)


def descend_float(
    model: dict[str, Any], gradient: dict[str, Any], rate: float
) -> dict[str, Any]:
    """参考更新：w' = w - rate * g（普通浮点减法，与生产 update 同运算）。"""
    return {
        "weights": [w - rate * g for w, g in zip(model["weights"], gradient["weight"])],
        "bias": model["bias"] - rate * gradient["bias"],
    }


def float_chain(
    train_rows: Sequence[dict[str, Any]],
    initial_model: dict[str, Any],
    rate: float,
    rounds: int,
) -> list[dict[str, Any]]:
    """独立推演完整多轮：每轮在 Oracle 自己的当前权重上做全量更新。

    返回长度 ``rounds`` 的列表，第 ``r`` 项对应第 ``r`` 轮（r 从 1 起）::

        {"round": r, "gradient": <全轮梯度>, "model": <更新后权重>}
    """
    model = copy.deepcopy(initial_model)
    trace: list[dict[str, Any]] = []
    for r in range(1, rounds + 1):
        gradient = full_gradient_float(train_rows, model["weights"], model["bias"])
        model = descend_float(model, gradient, rate)
        trace.append({"round": r, "gradient": gradient, "model": copy.deepcopy(model)})
    return trace


def evaluate_float(
    holdout_rows: Sequence[dict[str, Any]], model: dict[str, Any]
) -> list[dict[str, Any]]:
    """独立留出评估参考：逐行预测、平方误差与 fsum MSE。"""
    results = []
    squares = []
    for row in holdout_rows:
        prediction = predict_float(model["weights"], model["bias"], row["x"])
        square = (prediction - row["y"]) ** 2
        results.append({"id": row["id"], "prediction": prediction, "square": square})
        squares.append(square)
    mse = math.fsum(squares) / len(holdout_rows)
    for item in results:
        item["mse"] = mse
    return results


# ---------------------------------------------------------------------------
# Decimal 高精度参考：噪声底标定用
# ---------------------------------------------------------------------------

def _decimal(value: Any) -> Decimal:
    # 对 float 用其最短十进制表示（即 JSON 线上文本），对 int/str 直接构造。
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(str(value))


def predict_decimal(
    weights: Sequence[Any], bias: Any, x: Sequence[Any]
) -> Decimal:
    total = Decimal(0)
    for w, v in zip(weights, x):
        total += _decimal(w) * _decimal(v)
    return _decimal(bias) + total


def full_gradient_decimal(
    rows: Sequence[dict[str, Any]],
    weights: Sequence[Any],
    bias: Any,
) -> dict[str, Any]:
    errors = [predict_decimal(weights, bias, r["x"]) - _decimal(r["y"]) for r in rows]
    n = Decimal(len(rows))
    width = len(weights)
    weight_grad = [
        (Decimal(2) * sum((e * _decimal(r["x"][j]) for e, r in zip(errors, rows)), Decimal(0))) / n
        for j in range(width)
    ]
    bias_grad = Decimal(2) * sum(errors, Decimal(0)) / n
    loss = sum((e * e for e in errors), Decimal(0)) / n
    return {"n": len(rows), "weight": weight_grad, "bias": bias_grad, "loss": loss}


def decimal_chain(
    train_rows: Sequence[dict[str, Any]],
    initial_model: dict[str, Any],
    rate: Any,
    rounds: int,
) -> list[dict[str, Any]]:
    weights = [_decimal(w) for w in initial_model["weights"]]
    bias = _decimal(initial_model["bias"])
    eta = _decimal(rate)
    trace = []
    for r in range(1, rounds + 1):
        gradient = full_gradient_decimal(train_rows, weights, bias)
        weights = [w - eta * g for w, g in zip(weights, gradient["weight"])]
        bias = bias - eta * gradient["bias"]
        trace.append(
            {
                "round": r,
                "gradient": gradient,
                "model": {"weights": list(weights), "bias": bias},
            }
        )
    return trace


def decimal_to_float(value: Decimal) -> float:
    return float(value)


# ---------------------------------------------------------------------------
# 偏差度量
# ---------------------------------------------------------------------------

def scalar_errors(actual: float, expected: float) -> tuple[float, float]:
    """返回 (绝对差, 相对差)；相对差以两者量级的较大者为尺度，近零时退化为绝对差。"""
    abs_diff = abs(float(actual) - float(expected))
    scale = max(abs(float(actual)), abs(float(expected)), 1e-300)
    return abs_diff, abs_diff / scale


def vector_max_errors(
    actual: Sequence[float], expected: Sequence[float]
) -> tuple[float, float]:
    """向量分量的最大 (绝对差, 相对差)。"""
    max_abs = 0.0
    max_rel = 0.0
    for a, e in zip(actual, expected):
        abs_diff, rel = scalar_errors(a, e)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel)
    return max_abs, max_rel
