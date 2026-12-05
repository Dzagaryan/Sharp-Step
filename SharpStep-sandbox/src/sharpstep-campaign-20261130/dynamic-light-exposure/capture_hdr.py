"""Known 3-D Lambertian texture under world-fixed HDR lighting, moving shadow and local electrical modulation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import cv2
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent/'preview-motor';sys.path.insert(0,str(P))
from controller import read,view,pose_query,visual_pair,MID
from observations import rays,mirror_at
from authority import score_pt
cv2.setNumThreads(1)
LIGHTS=('uniform','window','shadow','flicker')
MS=np.array([4.,1000/120,10.,1000/60]);S=[(m,g) for m in MS for g in (1,4)]
F=276.;YY,XX=np.indices((216,384),dtype=np.float32);LATERAL=(191.5-XX)/F;UP=(107.5-YY)/F
LUMA=np.array([.2126,.7152,.0722],dtype='f4')
def lum(x):return x[...,0]*LUMA[0]+x[...,1]*LUMA[1]+x[...,2]*LUMA[2]
def log_lum(x):return np.log1p(np.maximum(0,lum(x)))/np.log(17.)
def decoded(raw,ms,g):return raw.astype('f4')*(1200./(255*g*120*ms/8))
def sample_e(lin,ms,seed):
    rng=np.random.default_rng(seed);true=rng.poisson(np.maximum(lin,0)*np.float32(120*ms/8));return np.clip(true,0,1200)+rng.normal(0,2,true.shape).astype('f4')
def raw_from_e(e,g):return np.rint(np.clip(e*g*(255/1200),0,255)).astype(np.uint8)
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def scene_params(seed):
    r=np.random.default_rng(seed+71801)
    return dict(edge=float(r.uniform(-.32,.32)),side=float(r.choice([-1,1])),speed=float(r.choice([-1,1])*r.uniform(.9,2.2)),
      freq=int(r.choice([100,120])),phase=float(r.uniform(0,2*np.pi)),phase2=float(r.uniform(0,2*np.pi)))
def radiance(cam,p,r,t,b,sp):
    cam.paint(p,r)
    mat=(cam.basis.T@r).astype('f4');pos=(cam.basis.T@(p-cam.origin)).astype('f4')
    world_y=pos[1]+cam.depth*(mat[1,0]+mat[1,1]*LATERAL+mat[1,2]*UP)
    world_z=pos[2]+cam.depth*(mat[2,0]+mat[2,1]*LATERAL+mat[2,2]*UP)
    sign=sp['side'];edge=sp['edge']
    # A finite vertical opening on the surfaces; its angle in the image follows the actual camera.
    opening=smooth((sign*(world_y-edge)+.065)/.13)*smooth((world_z+.58)/.18)*smooth((1.55-world_z)/.22)
    penumbra=smooth((sign*(world_y-edge-sp['speed']*(t-b))+.09)/.18)
    window=.24+8.5*opening
    shadow=.24+7.3*penumbra
    flicker=.24+8.5*opening*(1+.78*np.sin(2*np.pi*sp['freq']*t+sp['phase']))
    base=cam.linear.copy()
    # Same fixed optical low pass for all gains, photons, center ground truth and illuminated scenes.
    return np.stack([cv2.GaussianBlur(v,(3,3),.65) for v in (base,base*window[...,None],base*shadow[...,None],base*flicker[...,None])])
def exposure(cam,query,c,ms,b,sp):
    times=np.array([c]) if ms==0 else c+((np.arange(12)+.5)/12-.5)*ms/1000
    p,r=query(times);acc=0.
    for t,a,rot in zip(times,p,r):acc=acc+radiance(cam,a,rot,t,b,sp)
    return acc/len(times)
def doprior(cam,query,times,raw,anchor,regions):
    ret=[]
    for k in range(4):
        a=cv2.cvtColor(raw[anchor-1,k],cv2.COLOR_RGB2GRAY);z=cv2.cvtColor(raw[anchor,k],cv2.COLOR_RGB2GRAY)
        xy,old,ok=visual_pair(a,z);good=np.flatnonzero(ok)
        if not len(good):good=np.arange(len(xy))
        idx=good[np.argmin(((xy[good]-MID)**2).sum(1))];uv=xy[idx:idx+1]
        p,r=query(np.array([times[anchor]]));cam.paint(p[0],r[0]);world=(rays(uv)*mirror_at(cam.depth,uv)[:,None])@r[0].T+p[0]
        ret.append((world,uv[0]))
    return ret
def region_xy(point,visible):
    x,y=np.rint(point).astype(int) if visible else (192,108)
    x=int(np.clip(x,24,360));y=int(np.clip(y,24,192));return x-24,y-24,x+24,y+24
def make(spec):
    k=spec['clip_id'];dst=H/'dev'/k
    if (dst/'metrics.npz').exists():return
    dst.mkdir(exist_ok=True)
    d=P/'confirmation/runs'/k/'zero';seed=spec['scene_seed'];b=spec['packet']['apply_sim_s'];cut=b-.020;g=(np.arange(150)+.5)/30
    j=int(np.argmin(abs(g-b-.035)));a=int(np.flatnonzero(g+.012<=cut+1.e-9)[-1]);pre_ids=np.arange(a-3,j)
    with np.load(d/'physics/trajectory.npz') as z:query=pose_query(z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
    cam=view(spec,query,b);sp=scene_params(seed)
    prev=[]
    for ix in pre_ids:
        lin=exposure(cam,query,g[ix],8.,b,sp)
        prev.append(np.stack([raw_from_e(sample_e(lin[l],8.,[seed,ix,l,911]),1) for l in range(4)]))
    prev=np.stack(prev);points=doprior(cam,query,g[pre_ids],prev,int(a-pre_ids[0]),None)
    np.savez_compressed(dst/'prior.npz',frames=prev,ids=pre_ids,selection=a,centers=g[pre_ids],uv=[u for _,u in points])
    means=np.empty((4,2,8,4,5));cases=[];refs=[];boxes=[];visarray=[]
    for ci,ix in enumerate([j,j+1]):
        gt=exposure(cam,query,g[ix],0.,b,sp);refs.append(gt.astype('f2'));tone=np.stack([log_lum(v) for v in gt])
        xy=[];bb=[];vs=[]
        for l,(world,u) in enumerate(points):
            coord,seen=score_pt(world,cam,query,g[ix]);bb.append(region_xy(coord[0],seen[0]));vs.append(bool(seen[0]));xy.append(coord[0])
        boxes.append(bb);visarray.append(vs)
        raw0=np.empty((4,8,216,384,3),dtype=np.uint8)
        for jms,ms in enumerate(MS):
            lin=exposure(cam,query,g[ix],ms,b,sp)
            for l in range(4):
                x0,y0,x1,y1=bb[l]
                for draw in range(4):
                    e=sample_e(lin[l],ms,[seed,ix,jms,l,draw+441])
                    for gi,gain in enumerate((1,4)):
                        arm=2*jms+gi;raw=raw_from_e(e,gain)
                        if draw==0:raw0[l,arm]=raw
                        err=(log_lum(decoded(raw,ms,gain))-tone[l])**2
                        means[l,ci,arm,draw]=[err.mean(),err[y0:y1,x0:x1].mean(),np.mean(raw>=254),np.mean(raw<=2),np.mean(np.abs(cv2.Laplacian(lum(raw.astype('f4'))/255.,cv2.CV_32F)))]
        cases.append(raw0)
    # Capture raw integer bytes before any display transform, by actual schedule and noise draw 0.
    np.savez_compressed(dst/'observed.npz',raw=np.stack(cases,axis=1),reference=np.stack(refs,axis=1))
    np.savez_compressed(dst/'metrics.npz',metrics=means,boxes=np.array(boxes).transpose(1,0,2),visible=np.array(visarray).T,center=g[[j,j+1]],b=b,
                        eperwhite8=120,fullwell=1200,read_noise=2,laser=np.array([sp['edge'],sp['side'],sp['speed'],sp['freq'],sp['phase']]))
def worker(job):
    core,ss=job;os.sched_setaffinity(0,{core})
    for s in ss:make(s);print('captured',s['clip_id'],flush=True)
if __name__=='__main__':
    d=read(P/'confirmation/design.json');ss=d['clips'][:36];assert len({s['family'] for s in ss})==12
    cores=[2,4,6,7]
    with ProcessPoolExecutor(4) as ex:list(ex.map(worker,[(c,ss[i::4]) for i,c in enumerate(cores)]))
