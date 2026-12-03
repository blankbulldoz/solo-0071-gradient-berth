import math
from .errors import require


def predict(weights, bias, x):
    value = bias + math.fsum(w*v for w,v in zip(weights,x))
    require(math.isfinite(value), '预测计算溢出')
    return value


def initial(width):
    return {'weights':[0.] * width,'bias':0.}
