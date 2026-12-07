from .datasets import partition


def split(data, size, round_number):
    rows = partition(data,'train')
    return [{'id':f'{round_number}.{i//size+1}','rows':[r['id'] for r in rows[i:i+size]],'status':'waiting','attempt':0,'lease':None,'backups':[],'result':None} for i in range(0,len(rows),size)]


def samples(data, shard):
    by_id = {r['id']:r for r in data['rows']}
    return [by_id[key] for key in shard['rows']]
