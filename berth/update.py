import math
from .errors import require


def descend(model, gradient, rate):
    weights=[w-rate*g for w,g in zip(model['weights'],gradient['weight'])]
    bias=model['bias']-rate*gradient['bias']
    require(all(math.isfinite(x) and abs(x)<=1e100 for x in [*weights,bias]),'本轮更新超出数值范围')
    return {'weights':weights,'bias':bias}
