"""Frozen zero-shot transfer to real ANYmal JPEG photographs with artificial RAW12 mosaics."""
import json,csv
import numpy as np
from shared import *
code=load('dual_python_runtime',D/'dual.py');Dual,make_outputs,ps=code.Dual,code.make_outputs,code.ps
def run():
    corpus=BASE/'cfa-camera-transfer';spec=read(corpus/'design.json');rows=[];rt=Dual()
    for mission in sorted(p.name for p in (corpus/'data/test').iterdir()):
        for start in spec['test']:
            with np.load(corpus/'data/test'/mission/f'{start}.npz') as ar:
                gt=ar['sharp'];codes=ar['raw_50']
                arm=[];ch=[]
                for q,y in zip(codes,gt):
                    imgs,ix=make_outputs(rt,pack(q),y)
                    arm.append({k:ps(b,y) for k,b in imgs.items()});ch.append(ix)
                avg={k:float(np.mean([d[k] for d in arm])) for k in arm[0]}
            archive=read(corpus/'scores'/mission/f'{start}.json')['results']['50']
            for name in ['camera','old_cam','raw12_detail','burst_rgb']:
                avg['archive_'+name]=archive[name]['quality']['rgb']['db'][0]
            rows.append(dict(mission=mission,start=start,n=len(gt),old_selected_fraction=float(np.mean(np.array(ch)==0)),**avg))
        print(mission,flush=True)
    rt.close();assert len(rows)==88
    with (D/'external.csv').open('w') as stream:wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    cases=sorted(set(r['mission'] for r in rows));table={m:{v:np.mean([r[v] for r in rows if r['mission']==m]) for v in rows[0] if v not in ('mission','start','n')} for m in cases}
    macro={v:np.mean([a[v] for a in table.values()]) for v in table[cases[0]]}
    draw=np.random.default_rng(864912).integers(8,size=(12000,8));effects={}
    for v in avg:
        diff=np.array([table[m]['switch']-table[m][v] for m in cases]);lo,hi=np.quantile(diff[draw].mean(1),[.025,.975])
        effects[v]=dict(point=diff.mean(),lo=lo,hi=hi)
    write(D/'external-results.json',dict(missions=8,windows=88,frames=sum(r['n'] for r in rows),macro=macro,effects=effects,by_mission=table))
if __name__=='__main__':run()
