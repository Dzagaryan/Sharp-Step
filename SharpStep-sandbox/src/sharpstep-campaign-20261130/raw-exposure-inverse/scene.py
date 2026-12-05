"""Common truthful timestamps, regularization weights and exposure registration fields."""
from pathlib import Path
import sys,json,time,os
import numpy as np
import cv2,torch
D=Path(__file__).resolve().parent;BASE=D.parent
sys.path.insert(0,str(BASE/'exposure-inverse'))
import features as fx
from fuse import project,visual_maps,corrections,warp,inside
from cfa import mosaic,to8
from raw_model import Map,solve
import importlib.util
_cfg=importlib.util.spec_from_file_location("rawinv_reference_post_fit",BASE/"exposure-inverse/fit.py")
_fit=importlib.util.module_from_spec(_cfg);_cfg.loader.exec_module(_fit)
ridge_weights=_fit.weights
GRID=fx.GRID
SAMPLE=(np.arange(5)+.5)/5-.5
MODES=['instant','visual','visual90','gyro','gyro90','sham','command','legs','oracle']
SCALES=[.25,.60,1.]
def rd(p):return json.loads(Path(p).read_text())
def wr(p,j):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(j,allow_nan=False,indent=1)+'\n');tmp.replace(p)
def make_inst(root,spec):
    cfg=rd(BASE/'odometry-restoration/fk.json');alignment=rd(BASE/'odometry-restoration/clock-selection.json')
    k=spec['clip_id']
    with np.load(root/'motion'/(k+'.npz')) as z:
        param=np.asarray(cfg['params'])
        path,left=fx.shifts(z,param,cfg['threshold_n'],alignment['alpha'],alignment['beta'])
        _,cmd,_=fx.streams(z,param,cfg['threshold_n'])
        command=fx.DeadReckoning(cmd.t,path.w.copy(),cmd.v.copy());cmdleft=fx.DeadReckoning(cmd.t,left.w.copy(),cmd.v.copy())
        sens=fx.dev.bank.reference.sensors(z)
    cam=fx.dev.bank.reference.Renderer(root/'motion'/(k+'.npz'),spec['scene_seed'],True)
    geom=D/'instrument'/root.parent.name/root.name;fx.dev.bank.reference.area.HERE=geom;fx.dev.bank.reference.area.correct(cam,k);cam.call=fx.dev.bank.optics.fast_sharp()
    return path,left,command,cmdleft,cam,sens
def fields(inst,clock,ms,guide):
    path,left,cmd,cmdleft,cam,_=inst;out={m:[] for m in MODES};p0,r0=cam.poses(clock);depth=[]
    gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in guide];aud=[]
    for k,t in enumerate(clock):
        sample=t+SAMPLE*ms*.001;cut=t+ms*.0005
        p,r=fx.causal_pose(path,left,sample,cut);pc,rc=fx.causal_pose(cmd,cmdleft,sample,cut)
        os,rs=fx.causal_pose(path,left,sample-.20,cut-.2);po,ro=cam.poses(sample)
        ii=np.searchsorted(path.t,sample,side='right')-1;use=ii+(path.t[np.minimum(ii+1,len(path.t)-1)]<=cut+1e-12)
        latest=path.t[use].max();assert latest<=cut+1e-12 and min(ii)>=0
        aud.append(dict(frame=k,center=t,cutoff=cut,latest_inertial=latest))
        vis=np.zeros_like(GRID)
        if k:
            flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(gray[k],gray[k-1],None)
            vis=flow*ms*.001/(t-clock[k-1])
        out['instant'].append(None)
        out['visual'].append(np.asarray([GRID+v*vis for v in SAMPLE],'f4') if k else None)
        out['visual90'].append(np.asarray([GRID+v*fx.pairwise90(vis) for v in SAMPLE],'f4') if k else None)
        gyro=fx.lookups(p,r,2.,False)
        out['gyro'].append(np.asarray(gyro,'f4'));out['gyro90'].append(np.asarray([GRID+fx.pairwise90(m-GRID) for m in gyro],'f4'))
        out['legs'].append(np.asarray(fx.lookups(p,r,2.),'f4'));out['command'].append(np.asarray(fx.lookups(pc,rc,2.),'f4'))
        out['sham'].append(np.asarray(fx.lookups(os,rs,2.,False),'f4'))
        center=len(sample)//2;assert abs(sample[center]-t)<1e-10
        m=[]
        for j,(pt,rot) in enumerate(zip(po,ro)):
            cam.paint(pt,rot);z=cam.depth.copy().clip(.08)
            if j==center:depth.append(z)
            m.append(fx.projected(ro[center].T@rot,ro[center].T@(pt-po[center]),z))
        out['oracle'].append(np.asarray(m,'f4'))
    return out,depth,p0,r0,aud
def weighted(j,k,guide,raw,modes,ms,l,visibility=None):
    vals=mosaic(guide[k]).astype('f4');dose=l*ms/8.;sigma2=vals*255/dose+9*(255/dose)**2
    std=(255*255*.28/dose+9*(255/dose)**2)/np.maximum(1.,sigma2)
    w=np.clip(std,.2,3.)*((raw[k]>0)&(raw[k]<4095))
    if k==j:return w
    fw,rev=modes[k,j],modes[j,k];fb=np.linalg.norm(fw+warp(rev-GRID,fw)-GRID,axis=2)
    err=cv2.blur(cv2.absdiff(guide[k],warp(guide[j],fw)).mean(2).astype('f4'),(5,5))
    conf=np.exp(-.5*((err/(4+1.5*np.sqrt(sigma2)))**2+(fb/1.5)**2))*inside(fw)
    return w*conf*(visibility[k,j] if visibility is not None else 1.)
def post_weights():
    spec=rd(BASE/'exposure-inverse/selection.json')['validation']['50']; mats=[]
    for i in range(1,21):
        with np.load(BASE/'exposure-inverse/stats'/f'{i:04d}.npz') as ar:mats.append(ar['m_50'])
    train=np.sum(mats,axis=0)
    return {m:ridge_weights(train,m,spec['ridge'][m]).astype('f4') for m in ('visual','isotropic')}
def light_posts(base,guide,clock,ms,weights):
    result={k:[] for k in weights};gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in guide]
    for j,rgb8 in enumerate(base):
        rgb=rgb8.astype('f4');g=cv2.cvtColor(rgb8,cv2.COLOR_RGB2GRAY).astype('f4')
        mean=cv2.boxFilter(g,-1,(7,7),borderType=cv2.BORDER_REPLICATE);std=np.maximum(cv2.boxFilter(g*g,-1,(7,7),borderType=cv2.BORDER_REPLICATE)-mean*mean,0)**.5
        groups=np.digitize(g,(44.,108.))*3+np.digitize(std,(5.,18.))
        feat=[rgb-cv2.GaussianBlur(rgb,(0,0),s,borderType=cv2.BORDER_REPLICATE) for s in (.65,1.3,2.4,4.)]
        v=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(gray[j],gray[j-1],None)*(ms/1000/(clock[j]-clock[j-1])) if j else np.zeros_like(GRID)
        feat.extend([fx.residual(rgb,[GRID+w*o for w in fx.TENSOR]) for o in (v,fx.pairwise90(v))])
        for name,wt in weights.items():
            val=rgb.copy()
            for h,f in enumerate(feat):
                if np.any(wt[:,h]):val+=wt[groups,h,None]*f
            result[name].append(to8(val))
    return {f'post-{k}':np.stack(v) for k,v in result.items()}
