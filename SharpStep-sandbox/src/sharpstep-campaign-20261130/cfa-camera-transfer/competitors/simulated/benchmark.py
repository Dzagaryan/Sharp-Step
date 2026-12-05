"""Secondary, previously measured worlds. No TEST access during VAL selection."""
from pathlib import Path
import sys
import time
import json
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import BASE,HERE,LEVELS,save_json
from bm import GRID,spatial,temporal,ev
OUT=HERE/'simulated'
FRESH=BASE/'cfa-independent'

def jobs(stage):
    if stage=='val':
        return ev.make_jobs('val')
    ids=[v['clip_id'] for v in json.loads((FRESH/'design.json').read_text())['clips'][:15]]
    return [(k,s,FRESH/'images'/k/f'{s}.npz') for k in ids for s in json.loads((FRESH/'images'/k/'complete.json').read_text())['windows']]

def run(stage,lane,lanes):
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    if stage=='test':
        assert (OUT/'selection.json').is_file()
        selection=json.loads((OUT/'selection.json').read_text())
    for k,start,p in jobs(stage)[lane::lanes]:
        dst=OUT/stage/k/f'{start}.json'
        if dst.is_file(): continue
        result={}
        with np.load(p) as a:
            gt=a['sharp'][-12:]
            for l,ms in LEVELS:
                if stage=='val':
                    u=np.stack([ev.mosaic(v) for v in a[f'raw_{l}_{ms}'][-12:]])
                    raw=np.rint(128+u.astype('f4')*(3840/255)).astype('u2')
                    grid=[(n,g,t) for n,ss in GRID.items() if not n.startswith('ff') for g in ss for t in (False,True)]
                else:
                    raw=a[f'raw_{l}']
                    grid=[(s[0],float(s[1]),s[2]=='four') for s in [selection[str(l)][t].split('-') for t in ['direct','four']]]
                options={}
                for n,g in dict.fromkeys((n,g) for n,g,t in grid):
                    color=spatial(raw,l,ms,n,g)
                    for _,_,hist in [v for v in grid if v[:2]==(n,g)]:
                        name=f'{n}-{g}-'+('four' if hist else 'direct')
                        rgb=temporal(color,l,ms) if hist else color
                        if stage=='val':
                            options[name]=ev.previous.metric(rgb,gt)['db'][0]
                        else:
                            info=ev.photo_metrics(rgb,gt)
                            info['tracks']=ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb],a['truth'],int(a['n_all']))
                            options['bm_native_four' if hist else 'bm_native_direct']=info
                result[l]=options
        save_json(dst,dict(route=k,start=start,results=result));print(stage,k,start,flush=True)

def freeze():
    items=[]
    for k,s,_ in jobs('val'):
        p=OUT/'val'/k/f'{s}.json'
        while not p.is_file():time.sleep(2)
        items.append(json.loads(p.read_text())['results'])
    assert len(items)==30
    chosen={}
    for l,_ in LEVELS:
        values={a:np.mean([w[str(l)][a] for w in items]).item() for a in items[0][str(l)]}
        def top(s):return sorted([k for k in values if k.endswith(s)],key=lambda k:(-values[k],k))[0]
        chosen[l]=dict(direct=top('direct'),four=top('four'),development=values)
    save_json(OUT/'selection.json',chosen)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
