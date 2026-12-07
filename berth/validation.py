import math
from .errors import require


def integer(value, low, high, label):
    require(type(value) is int and low <= value <= high, f'{label}须为 {low} 至 {high} 的整数')
    return value


def number(value, label):
    require(type(value) in (int, float) and abs(value) <= 1e6 and math.isfinite(value), f'{label}须为有限数值，绝对值不超过一百万')
    return float(value)


def vector(value, width):
    require(isinstance(value, list) and len(value) == width, '向量宽度不符')
    return [number(x, '向量元素') for x in value]


def name(value):
    require(isinstance(value, str) and 0 < len(value.strip()) <= 80, '名称长度无效')
    return value.strip()


def flag(value, label):
    require(type(value) is bool, f'{label}须为布尔值')
    return value
