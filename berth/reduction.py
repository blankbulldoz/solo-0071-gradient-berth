import math
from .errors import require


def aggregate(shards):
    require(shards and all(s['status']=='done' for s in shards),'尚有分片未完成')
    parts=[s['result'] for s in shards]
    n=sum(p['n'] for p in parts)
    return {'n':n,'weight':[math.fsum(p['weight'][j]*p['n'] for p in parts)/n for j in range(len(parts[0]['weight']))],'bias':math.fsum(p['bias']*p['n'] for p in parts)/n,'loss':math.fsum(p['loss']*p['n'] for p in parts)/n}
