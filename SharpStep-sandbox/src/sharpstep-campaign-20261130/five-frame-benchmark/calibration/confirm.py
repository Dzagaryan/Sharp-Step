from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import time
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import calibrate as diag
from tiled import tiled_sequence
src=diag.importlib.util.spec_from_file_location('primary_fiveframe_evaluation',HERE.parent/'score.py')
prev=diag.importlib.util.module_from_spec(src);src.loader.exec_module(prev)
ROOT=HERE.parent.parent/'cfa-independent'

def jobs():
    # New independent optical worlds first. Score 30/60 before staging old domains.
    ids=json.loads((ROOT/'design.json').read_text())['clips'];rows=[]
    for q in ids:
        k=q['clip_id'];p=ROOT/'images'/k
        while not (p/'complete.json').exists():
            time.sleep(2)
        for start in json.loads((p/'complete.json').read_text())['windows']:
            rows.append(('fresh',k+'_'+str(start),k,p/(str(start)+'.npz')))
    return rows+prev.jobs()

def lane(job):
    mode,rows,cpu=job
    os.sched_setaffinity(0,set(cpu));torch.set_num_threads(len(cpu));cv2.setNumThreads(1)
    p=HERE/f'selection-{mode}.json'
    while not p.is_file():
        time.sleep(1)
    cfg=json.loads(p.read_text());method=cfg['selected']
    models={l:diag.initialize(mode) for l,ms in diag.LEVELS}
    if method=='calibrated':
        for l,m in models.items():
            m.load_state_dict(torch.load(HERE/'weights'/mode/f'{l}.pt',map_location='cpu',weights_only=True))
    for domain,key,source,path in rows:
        dest=HERE/'scores'/domain/mode/(key+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            continue
        with np.load(path) as a:
            sharp=a['sharp'][-12:];n=int(a['n_all']) if 'n_all' in a else 0;data={}
            for l,ms in diag.LEVELS:
                if domain=='fresh':
                    raw=np.rint((a[f'ideal_rgb_{l}'].astype('f4')-128)*(255./3840)).clip(0,255).astype('u1')
                else:
                    raw=a[f'raw_{l}_{ms}'][-12:]
                tic=time.monotonic()
                if method=='tiled':
                    v=tiled_sequence(models[l],raw,l,ms,mode=='centered')
                else:
                    v=prev.predict(models[l],raw,l,ms,mode=='centered')
                seconds=time.monotonic()-tic
                if domain=='fresh' and key=='0001_38':
                    # Independent literal path for frames at the cold and an interior time.
                    for j in (0,6):
                        other=diag.output(models[l],raw,l,ms,mode,j,method=='tiled');delta=np.abs(other.astype('i2')-v[j])
                        assert delta.max()<=1 and (delta!=0).mean()<.0003
                tr=prev.previous.measure_trajectories([cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in v],a['truth'],n) if n else None
                data[str(l)]=dict(rgb=prev.previous.metric(v,sharp),track=tr,seconds=seconds)
        tmp=dest.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(dict(id=key,source=source,mode=mode,method=method,anchors=n,scores=data),allow_nan=False)+'\n');tmp.replace(dest)
        print(mode,domain,key,flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    cores=((0,2),(4,6),(8,10)) if mode=='causal' else ((1,3),(5,7),(9,11))
    rows=jobs()
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(mode,rows[i::len(cores)],c) for i,c in enumerate(cores)]))
