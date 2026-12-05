"""Post-scoring observation model diagnostic; all truth accesses are evaluator only."""
from concurrent.futures import ProcessPoolExecutor
import os
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from common import HERE,SOURCE,FLU_FROM_OPTICAL,K,reference,optics,geometry,read,write,specs,neural,gray
from pose import initialize,sixdof
from common import module
local=module('stereo_pose_scoring',HERE/'score.py')
outputs,metric=local.outputs,local.metric

def trace(seq,uv0):
    uv=uv0.copy();ids=np.arange(len(uv))
    for past,now in zip(seq,seq[1:]):
        if not len(uv):break
        xy,ok,_=cv2.calcOpticalFlowPyrLK(past,now,uv[:,None],None,**geometry.LK)
        old,bok,_=cv2.calcOpticalFlowPyrLK(now,past,xy,None,**geometry.LK)
        uv1=xy[:,0];good=ok[:,0].astype(bool)&bok[:,0].astype(bool)&(np.linalg.norm(old[:,0]-uv,axis=1)<=1.)
        good&=np.all((uv1>=3)&(uv1<[381,213]),axis=1)
        ids,uv=ids[good],uv1[good]
    return ids,uv

def z_at(uv,depth,surface):
    # Bilinear inverse depth exactly interpolates a planar surface in a pinhole camera.
    xy=np.floor(uv).astype(int);x=xy[:,0].clip(0,382);y=xy[:,1].clip(0,214)
    dx,dy=(uv-xy).T
    four=np.stack([depth[y,x],depth[y,x+1],depth[y+1,x],depth[y+1,x+1]],axis=1)
    labels=np.stack([surface[y,x],surface[y,x+1],surface[y+1,x],surface[y+1,x+1]],axis=1)
    w=np.column_stack([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy])
    stable=np.isfinite(four).all(1)&(four.min(1)>.05)&(four.max(1)<1.03*four.min(1))&(labels==labels[:,:1]).all(1)
    good=stable&np.all((uv>=1)&(uv<[382,214]),axis=1)
    return 1/(w/four).sum(1),good

def stage(seq,right,scene,ref,stored):
    xyz,first=initialize(seq[0],right)
    ids,uv=trace(seq,first)
    assert len(ids)==stored['tracks']
    xyz,first=xyz[ids],first[ids]
    z,ok=z_at(first,*scene[0])
    rays=(np.column_stack([first,np.ones(len(first))])@np.linalg.inv(K).T)
    physical=rays*z[:,None]
    shift=Rotation.from_rotvec(ref['rot']).inv().apply(physical-ref['trans'])
    end=shift@K.T;ep=end[:,:2]/end[:,2:3]
    present,stable=z_at(ep,*scene[1])
    ok&=stable&(shift[:,2]>0)&(np.abs(present-shift[:,2]) < np.maximum(.015,.01*shift[:,2]))
    xyz,uv,end_uv,true_xyz=xyz[ok],uv[ok],ep[ok],physical[ok]
    rows={}
    for name,p,q in [('measured',xyz,uv),('depth',true_xyz,uv),('endpoint',xyz,end_uv),('both',true_xyz,end_uv)]:
        v=metric(sixdof(p,q),ref)
        rows[name]={k:v[k] for k in ('ok','reason','orientation_deg','translation_mm')}
    if rows['both']['ok']:
        assert rows['both']['orientation_deg']<1e-3 and rows['both']['translation_mm']<.02
    return dict(support=len(xyz),tracked=len(ids),depth_median_percent=float(np.median(np.abs(xyz[:,2]/true_xyz[:,2]-1))*100) if len(xyz) else None,
        inverse_depth_median_per_m=float(np.median(np.abs(1/xyz[:,2]-1/true_xyz[:,2]))) if len(xyz) else None,
        endpoint_median_px192=float(np.median(np.linalg.norm(uv-end_uv,axis=1))/2) if len(xyz) else None,cells=rows)

def lane(i):
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=neural.weights(841135,['motion'])
    phase='test';root=SOURCE[phase]
    assert (HERE/'test-results.json').is_file()
    for spec in specs(phase)[i::3]:
        key=spec['clip_id'];dest=HERE/'mechanism'/f'{key}.json';out={}
        if dest.is_file():continue
        windows=read(HERE/'records/test'/key/'complete.json')['windows']
        if windows:
            camera=reference.Renderer(root/'motion'/(key+'.npz'),spec['scene_seed'],True)
            camera.call=optics.fast_sharp()
            geom=read(root/'geometry'/(key+'.json'))['scene']
            camera.bounds[:]=geom['bounds_min_m']+geom['bounds_max_m'];camera.boxes[:]=[obj['min_m']+obj['max_m'] for obj in geom['objects']]
            with np.load(root/'motion'/(key+'.npz')) as z:sensors=reference.sensors(z)
        for start in windows:
            with np.load(root/'images'/key/f'{start}.npz') as left,np.load(HERE/'captures/test'/key/f'{start}.npz') as right:
                centers=right['centers'];p,r=camera.poses(centers[[0,-1]])
                scene=[]
                for pp,rr in zip(p,r):
                    camera.paint(pp,rr);scene.append((camera.depth.copy(),camera.ids.copy()))
                ref={k:right[k] for k in ('rot','trans')}
                images=gray(left['sharp'][1:]);rs=gray(right['sharp'][None])[0]
                frames={'sharp':(images,rs)}
                for m,q,h in outputs(left['raw_50_20'][-12:],right['raw_50_20'],50,20,centers,sensors,bank,{'20-motion','20-single'}):frames['20-'+m]=(q,h)
            stored=read(HERE/'records/test'/key/f'{start}-50.json')['methods']
            out[str(start)]={m:stage(seq,r,scene,ref,stored[m]['own']) for m,(seq,r) in frames.items()}
        write(dest,out)

def report():
    full=[read(HERE/'mechanism'/(spec['clip_id']+'.json')) for spec in specs('test')]
    out={}
    for m in ('sharp','20-single','20-motion'):
        routes=[[w[m] for w in r.values()] for r in full]
        windows=sum(routes,[])
        summary={k:float(np.median([w[k] for w in windows if w[k] is not None])) for k in ('support','tracked','depth_median_percent','inverse_depth_median_per_m','endpoint_median_px192')}
        for c in ('measured','depth','endpoint','both'):
            agg=[]
            for rr in routes:
                pairs=[[v[c]['orientation_deg'],v[c]['translation_mm']] for w in rr if (v:=w['cells'])[c]['ok']]
                if pairs:agg.append(np.mean(pairs,axis=0))
            summary[c]=dict(valid_windows=sum(w['cells'][c]['ok'] for w in windows),mean_world_cond=np.mean(agg,axis=0).tolist() if agg else None)
        out[m]=summary
    write(HERE/'mechanism-results.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(lane,range(3)))
    report()
