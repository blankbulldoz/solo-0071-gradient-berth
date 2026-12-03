import tempfile, threading, urllib.request, urllib.error, json, sys, math
from pathlib import Path
from berth.server import server


def walkthrough():
    with tempfile.TemporaryDirectory() as folder:
        service=server(str(Path(folder)/'demo.sqlite3'),0)
        t=threading.Thread(target=service.serve_forever,daemon=True);t.start()
        base=f'http://127.0.0.1:{service.server_port}/api/berth/'
        def call(action, **payload):
            req=urllib.request.Request(base+action,data=json.dumps(payload).encode() if action!='overview' else None,headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req) as response:return json.load(response)
        def reject(action,**payload):
            try:call(action,**payload)
            except urllib.error.HTTPError as exc:
                if exc.code==400:return
                raise
            raise RuntimeError('期待领域约束拒绝')
        try:
            rows=[{'id':f'g{i}','split':'train' if i<5 else 'holdout','x':[i/3,1.0-i/8],'y':i/4+1} for i in range(7)]
            data=call('dataset',features=['响应','变化'],rows=rows)
            reject('dataset',features=['响应','响应'],rows=rows)
            call('node',name='青',capacity=2);call('node',name='岚',capacity=1)
            reject('node',name='青',capacity=2)
            reject('run',dataset='unknown',rounds=2,rate=.05,shard_size=2)
            run=call('run',dataset=data['id'],rounds=2,rate=.05,shard_size=2);key=run['id']
            reject('commit',run=key)
            first=call('claim',run=key,node='青',ttl=2)
            tail=call('claim',run=key,node='岚',ttl=4)
            reject('claim',run=key,node='青',ttl=2)
            call('pause',run=key);reject('advance',steps=2);call('resume',run=key)
            result=call('advance',steps=2);assert len(result['expired'])==1
            reject('submit',run=key,node='青',shard=first['id'],attempt=1)
            def submit(shard):return call('submit',run=key,node=shard['lease']['node'],shard=shard['id'],attempt=shard['attempt'])
            submit(tail);again=call('claim',run=key,node='青',ttl=2);assert again['attempt']==2
            submit(again);submit(call('claim',run=key,node='青',ttl=2));reject('artifact',run=key)
            committed=call('commit',run=key);assert committed['completed']==1 and committed['history'][0]['gradient']['n']==5
            expected=sum(-2*r['y'] for r in rows[:5])/5;assert math.isclose(committed['model']['bias'],-.05*expected)
            artifact=call('artifact',run=key);assert artifact['round']==1
            reject('restore',artifact=artifact['id'],rounds=1)
            reject('evaluate',artifact='unknown')
            restored=call('restore',artifact=artifact['id'],rounds=3);assert restored['model']==committed['model'] and restored['round']==2
            evaluated=call('evaluate',artifact=artifact['id']);assert len(evaluated['rows'])==2 and evaluated['mse']>0
            inferred=call('infer',artifact=artifact['id'],vectors=[rows[5]['x']]);assert math.isclose(inferred['predictions'][0],evaluated['rows'][0]['prediction'])
            reject('infer',artifact=artifact['id'],vectors=[[1]])
            for _ in range(3):submit(call('claim',run=key,node='青',ttl=3))
            assert call('commit',run=key)['status']=='complete'
            overview=call('overview');assert len(overview['runs'])==2 and len(overview['events'])>10
            print(json.dumps({'dataset':data['id'],'run':key,'round_one_samples':5,'artifact':artifact['id'],'restored':restored['id'],'mse':evaluated['mse'],'prediction':inferred['predictions'],'event_count':len(overview['events'])},ensure_ascii=False))
        finally:
            service.shutdown();service.server_close();t.join()

if __name__=='__main__':walkthrough()
