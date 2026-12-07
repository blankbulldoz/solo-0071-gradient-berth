from collections import Counter
from .drains import views as drain_views


def summarize(state):
    runs=[]
    for run in state['runs'].values():
        runs.append({**run,'counts':dict(Counter(s['status'] for s in run['shards']))})
    return {'clock':state['clock'],'datasets':list(state['datasets'].values()),'nodes':list(state['nodes'].values()),'runs':runs,'drains':drain_views(state),'artifacts':list(state['artifacts'].values()),'evaluations':list(state['evaluations'].values()),'events':state['events']}
