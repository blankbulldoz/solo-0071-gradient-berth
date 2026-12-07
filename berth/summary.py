from collections import Counter


def summarize(state):
    runs=[]
    for run in state['runs'].values():
        runs.append({**run,'counts':dict(Counter(s['status'] for s in run['shards']))})
    return {'clock':state['clock'],'datasets':list(state['datasets'].values()),'nodes':list(state['nodes'].values()),
            'runs':runs,'artifacts':list(state['artifacts'].values()),
            'evaluations':list(state['evaluations'].values()),
            'forks':list(state.get('forks',{}).values()),
            'fork_reports':list(state.get('fork_reports',{}).values()),
            'events':state['events']}
