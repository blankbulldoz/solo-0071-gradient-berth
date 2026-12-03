import math
from .model import predict
from .errors import require


def compute(model, rows):
    errors=[predict(model['weights'],model['bias'],r['x'])-r['y'] for r in rows]
    n=len(rows)
    result={'n':n,'weight':[2*math.fsum(e*r['x'][j] for e,r in zip(errors,rows))/n for j in range(len(model['weights']))],'bias':2*math.fsum(errors)/n,'loss':math.fsum(e*e for e in errors)/n}
    require(all(math.isfinite(v) for v in [*result['weight'],result['bias'],result['loss']]),'梯度不可表示')
    return result
