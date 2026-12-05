from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
src=importlib.util.spec_from_file_location('paired_scene_scoring',HERE.parent/'evaluate.py')
main=importlib.util.module_from_spec(src);src.loader.exec_module(main)
from fuse import project,visual_maps,corrections,to8,inside,warp
from fast import geometry
def scene_map(pos,rot,depth,ids,t,direction,speed,j,k):
    rs=(rot[k].T@rot[j]).astype('f4');trans=(rot[k].T@(pos[j]-pos[k])).astype('f4')
    p=cv2.transform(geometry.RAYS.astype('f4'),rs)*depth[j][...,None]+trans
    delta=(rot[k].T@direction).astype('f4')*float((t[k]-t[j])*speed)
    p+=(ids[j]==5)[...,None]*delta
    z=p[...,0];q=np.stack((191.5-276.*p[...,1]/z.clip(.001),107.5-276.*p[...,2]/z.clip(.001)),axis=-1).astype('f4')
    ok=(z>0)&inside(q)&(abs(warp(depth[k],q)-z)<.025+.02*z)
    return q,ok.astype('f4')
def run(job):
    cases,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    model=main.iv.load_small()['cfa'];cfg=json.loads((main.BASE/'mosaic-fusion/selection.json').read_text())
    for case in cases:
        k=case['clip_id'];src=main.BASE/'cfa-independent'
        with np.load(src/'motion'/(k+'.npz')) as z:sens=main.dev.bank.reference.sensors(z)
        for start in json.loads((src/'images'/k/'complete.json').read_text())['windows']:
            path=HERE.parent/'captures'/k/f'{start}.npz';out=HERE/'scores'/k/f'{start}.json';out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists():continue
            while not path.is_file():time.sleep(2)
            result={}
            with np.load(path) as a:
                ts=a['centers'];pos=a['pos'];rot=a['rot'];direction=a['world_displacement_direction'];rates=a['rates']
                for scenario in (0,1):
                    depth=a[f'depth_{scenario}'];ids=a[f'ids_{scenario}'];gt=a[f'sharp_{scenario}'];fg=ids==5
                    regions=dict(full=np.ones_like(fg),moving_object=fg,background=~fg,newly_visible=main.disoccluded(pos,rot,depth,ids))
                    maps={k:({}, {}) for k in ('rigid','scene')}
                    for j in range(len(ts)):
                        for t in range(max(j-3,0),min(j+4,len(ts))):
                            if j==t:continue
                            mr,vr=project(pos,rot,depth,j,t)
                            ms,vs=scene_map(pos,rot,depth,ids,ts,direction,rates[scenario],j,t)
                            if scenario==0:
                                np.testing.assert_array_equal(ms,mr);np.testing.assert_array_equal(vr,vs)
                            for m,v,key in ((mr,vr,'rigid'),(ms,vs,'scene')):
                                maps[key][0][j,t]=m;maps[key][1][j,t]=v
                    vals={}
                    for l,ms in main.LEVELS:
                        raw=to8(main.iv.corrected(a[f'raw_{scenario}_{l}']));_,aware=main.stream(raw,l,ms)
                        base=main.dev.ev.output(model,aware,l,ms,'video');guide=aware[...,3:6].copy();direct=aware[...,:3].copy()
                        _,operator,alpha=cfg[str(l)]['primary'].split('/')
                        m=visual_maps(guide,'dis',ts,sens,ms);sources=dict(maps);sources['dis']=(m,None)
                        scores={}
                        for mode,(q,ok) in sources.items():
                            diff=corrections(base,raw,direct,guide,q,ok,l,ms)[operator]
                            value=to8(base+float(alpha)*diff);scores[mode]=main.score_image(value,gt,regions)
                        if scenario==0:assert scores['scene']==scores['rigid']
                        vals[l]=scores
                    result[scenario]=vals
            tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(route=k,start=start,results=result),allow_nan=False)+'\n');tmp.replace(out);print(k,start,flush=True)
if __name__=='__main__':
    cases=json.loads((main.BASE/'cfa-independent/design.json').read_text())['clips'][:15];cores=(17,19,21,23)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(cases[i::4],core) for i,core in enumerate(cores)]))
