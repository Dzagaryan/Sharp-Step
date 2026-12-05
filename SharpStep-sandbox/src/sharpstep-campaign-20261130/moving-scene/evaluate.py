from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'mosaic-fusion'))
import development as dev
from fuse import project,visual_maps,corrections,to8,inside,warp
from cfa import stream,mhc,filter_planes,LEVELS
spec=importlib.util.spec_from_file_location('raw12_independent_evaluator',BASE/'cfa-independent/evaluate.py')
iv=importlib.util.module_from_spec(spec);spec.loader.exec_module(iv)
from fast import geometry
def observed(inputcodes,light,ms,centers,sensors,networks,choice):
    raw=to8(iv.corrected(inputcodes));_,aware=stream(raw,light,ms)
    initial=dev.ev.output(networks['cfa'],aware,light,ms,'video')
    single=dev.ev.output(networks['spatial'],aware,light,ms,'rgb')
    direct=aware[...,:3].copy();guide=aware[...,3:6].copy()
    coord=visual_maps(guide,'gyro',centers,sensors,ms)
    variants=corrections(initial,raw,direct,guide,coord,None,light,ms)
    _,kind,alpha=choice[str(light)]['primary'].split('/')
    classical=np.stack([to8(mhc(filter_planes(v,light,ms))) for v in iv.corrected(inputcodes)])
    return dict(base=initial,spatial=single,mhc=direct,classical=iv.detail(classical,light*ms/8),
        mosaic=to8(initial+float(alpha)*variants[kind]))

def disoccluded(pose,rot,depth,ids):
    masks=[np.zeros_like(depth[0],bool)]
    for j in range(1,len(depth)):
        # Map current background as a static world point and determine whether the
        # previous moving panel really occluded it by independently measured depth.
        local=cv2.transform(geometry.RAYS.astype('f4'),(rot[j-1].T@rot[j]).astype('f4'))*depth[j][...,None]+(rot[j-1].T@(pose[j]-pose[j-1])).astype('f4')
        z=local[...,0];q=geometry.project(local)
        prev=cv2.remap(ids[j-1],q,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
        depth0=cv2.remap(depth[j-1],q,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
        masks.append((ids[j]!=5)&inside(q)&(z>.08)&(prev==5)&(z>depth0+.03))
    return np.stack(masks)

def field_tracks(sharp,depth,ids,pose,rot,centers,direction,speed,fg):
    g=cv2.cvtColor(sharp[0],cv2.COLOR_RGB2GRAY)
    select=ids[0]==5 if fg else ids[0]!=5;mask=cv2.erode(select.astype('u1'),np.ones((5,5),'u1'))*255
    pts=cv2.goodFeaturesToTrack(g,80,.012,4,mask=mask)
    if pts is None:return None,0,0
    xy=pts[:,0];ii=np.rint(xy).astype(int);z=depth[0,ii[:,1],ii[:,0]]
    rays=np.column_stack([np.ones(len(xy)),(191.5-xy[:,0])/276,(107.5-xy[:,1])/276])
    world=pose[0]+(rays*z[:,None])@rot[0].T; coords=[];visible=[]
    identity=ids[0,ii[:,1],ii[:,0]]
    for j,t in enumerate(centers):
        moved=world+direction*speed*(t-centers[0]) if fg else world
        local=(moved-pose[j])@rot[j]
        uv=geometry.project(local);ij=np.rint(uv).astype(int);x=ij[:,0].clip(0,383);y=ij[:,1].clip(0,215)
        visible.append((uv[:,0]>=5)&(uv[:,0]<=378)&(uv[:,1]>=5)&(uv[:,1]<=210)&(local[:,0]>.05)&(ids[j,y,x]==identity)&(abs(local[:,0]-depth[j,y,x])<.025+.02*local[:,0]))
        coords.append(uv)
    include=np.stack(visible).all(0);tr=np.stack(coords)[:,include]
    return tr,len(xy),int(include.sum())

def score_image(rgb,target,regions):
    diff=(rgb.astype('f4')-target)**2
    out={}
    for name,mask in regions.items():
        count=int(mask.sum());out[name]=[float(diff[mask].sum(dtype='f8')),3*count,count]
    return out

def run(job):
    cases,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    nets=iv.load_small();cfg=json.loads((BASE/'mosaic-fusion/selection.json').read_text())
    for c in cases:
        k=c['clip_id'];src=BASE/'cfa-independent'
        with np.load(src/'motion'/(k+'.npz')) as z:sens=dev.bank.reference.sensors(z)
        for start in json.loads((src/'images'/k/'complete.json').read_text())['windows']:
            path=HERE/'captures'/k/f'{start}.npz';out=HERE/'scores'/k/f'{start}.json';out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists():continue
            while not path.is_file():time.sleep(2)
            result={}
            with np.load(path) as a:
                clock=a['centers'];pos=a['pos'];rots=a['rot'];direction=a['world_displacement_direction'];rates=a['rates']
                for scenario in (0,1):
                    target=a[f'sharp_{scenario}'];depth=a[f'depth_{scenario}'];ids=a[f'ids_{scenario}']
                    fg=ids==5;new=disoccluded(pos,rots,depth,ids)
                    regions=dict(full=np.ones_like(fg),moving_object=fg,background=~fg,newly_visible=new)
                    tr={tag:field_tracks(target,depth,ids,pos,rots,clock,direction,rates[scenario],flag) for tag,flag in [('foreground',True),('background',False)]}
                    values={}
                    for l,ms in LEVELS:
                        predictions=observed(a[f'raw_{scenario}_{l}'],l,ms,clock,sens,nets,cfg);scores={}
                        for name,rgb in predictions.items():
                            gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in rgb];tracks={}
                            for key,(truth,cnt,n) in tr.items():
                                val=dev.ev.previous.measure_trajectories(gray,truth,n)['standard']['all'] if n else {}
                                tracks[key]=dict(initial=cnt,visible_all=n,**val)
                            scores[name]=dict(regions=score_image(rgb,target,regions),tracks=tracks)
                        values[l]=scores
                    result[scenario]=dict(rate=float(rates[scenario]),coverage=[int(fg.sum()),int(new.sum()),int(fg.size)],methods=values)
            tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(route=k,start=start,results=result),allow_nan=False)+'\n');tmp.replace(out);print(k,start,flush=True)
if __name__=='__main__':
    assignment=json.loads((BASE/'cfa-independent/design.json').read_text())['clips'][:15];cores=(16,18,20,22)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(assignment[i::4],core) for i,core in enumerate(cores)]))
