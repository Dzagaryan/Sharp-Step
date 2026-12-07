"""Causal multi-rate packet joins and camera-motion priors. Unit of clock is ms."""
import json
from functools import lru_cache
import numpy as np
from camera import ROOT,TAU,LEADS,times,subset,relpose

HIST=np.array([300,240,200,160,125,100,80,65,50,40,30,20,15,10,5,0])
PERIODS=(2,4,5,8,16,20,30,40,50)
CMD_PERIODS=(0,5,10,20,40,50)
NOMINAL=(5,0,20,10,0)
@lru_cache(maxsize=150)
def route(key):
    d=ROOT/'routes'/key
    with np.load(ROOT/'images'/key/'flow.npz') as z:
        return np.load(d/'obs.npy',mmap_mode='r'),np.load(d/'action.npy',mmap_mode='r'),z['received'],z['flow']
def stamp(q,period,lag,phase):
    # First native IMU/proprio sample at t=1, lattice at phase mod period thereafter.
    shift=phase%period
    return (np.floor((q-lag-shift)/period)*period+shift).astype('i4').clip(1,7000)
def motor_tick(q,poll,phase):
    if poll:
        shift=phase%poll
        q=np.floor((q-shift)/poll)*poll+shift
    return np.floor((q-2)/20).astype('i4').clip(0,349)
def plan_clock(event,poll,phase):
    t=event['received']
    if poll:
        shift=phase%poll
        return int(np.ceil((t-shift)/poll)*poll+shift)
    return t
def leg_velocity(obs,im,j,i,base,robust=False):
    pos=obs[j-1,41:53].reshape(*j.shape,4,3)
    prev=obs[(j-base-1).clip(0),41:53].reshape(*j.shape,4,3)
    w=obs[im-1,7:10]
    v=-(pos-prev)*(1000/base)-np.cross(w[...,None,:],pos)
    force=obs[i-1,37:41].clip(0,300)
    weights=force*(force>=12)
    avg=(weights[...,None]*v).sum(-2)/(weights.sum(-1,keepdims=True)+1e-6)
    if robust:
        for _ in range(2):
            r=np.linalg.norm(v-avg[...,None,:],axis=-1)
            wt=weights/np.maximum(1.,r/.12)
            avg=(wt[...,None]*v).sum(-2)/(wt.sum(-1,keepdims=True)+1.e-6)
    return avg+np.cross(w,np.array([.15,0,.15])),w
def observation(r,c,expo,lead,profile):
    obs,action,receipts,flow=route(r['key'])
    imu,poll,enc,force,phase=profile
    c=np.asarray(c);expo=np.broadcast_to(expo,c.shape);lead=np.broadcast_to(lead,c.shape)
    op=c-expo/2;cl=c+expo/2
    cut=np.where(lead<0,cl,op-lead)
    q=cut[:,None]-HIST
    im=stamp(q,imu,2,phase);j=stamp(q,enc,6,phase);ft=stamp(q,force,3,phase)
    m=motor_tick(q,poll,phase);ix=np.searchsorted(receipts,q,side='right')-1
    assert (ix>=0).all() or np.all(q[ix<0]<receipts[0])
    ix=np.minimum(ix,(np.searchsorted(receipts,c+12,side='left')-1)[:,None])
    assert np.all((ix<0)|(receipts[ix.clip(0)]<c[:,None]+12))
    pix=flow[ix.clip(0)].copy();pix[ix<0]=0
    age=np.where(ix>=0,q-receipts[ix.clip(0)],300)
    ages=np.stack([q-im,q-j,q-ft,age],axis=-1)/100
    sx=np.concatenate([obs[im-1,7:13],obs[j-1,13:37],obs[ft-1,37:41].clip(0,400),obs[j-1,41:53],pix,ages],-1)
    e=r['packet'];pr=plan_clock(e,poll,phase)
    got=(q>=pr)&(q<=e['end'])
    plan=np.stack([got,got*e['yaw'],got*(e['apply']-q)/1000,got*(e['end']-q)/1000],-1)
    cx=np.concatenate([action[m],((q-m*20)/100)[:,:,None],plan],axis=-1)
    # Integrate measured increments while causally holding the final received packet after cutoff.
    steps=c[:,None]+expo[:,None]*(TAU[:-1]+np.diff(TAU)*.5)
    im=np.minimum(stamp(steps,imu,0,phase),stamp(cut,imu,2,phase)[:,None])
    j=np.minimum(stamp(steps,enc,0,phase),stamp(cut,enc,6,phase)[:,None])
    ft=np.minimum(stamp(steps,force,0,phase),stamp(cut,force,3,phase)[:,None])
    v,w=leg_velocity(obs,im,j,ft,enc)
    vr,_=leg_velocity(obs,im,j,ft,enc,True)
    p=np.concatenate([v,w],-1);rob=np.concatenate([vr,w],-1)
    # Past issued body movement, or last value held; known scheduled yaw replaces it only inside its own interval.
    actid=motor_tick(np.minimum(steps,cut[:,None]),poll,phase)
    body=action[actid,:3]
    nom=np.zeros_like(p);nom[:,:,:2]=body[:,:,:2];nom[:,:,5]=body[:,:,2]
    armed=(cut[:,None]>=pr)&(steps>=e['apply'])&(steps<e['end'])
    nom[:,:,5]=np.where(armed,e['yaw'],nom[:,:,5])
    acc=obs[im-1,10:13]; gravity=obs[stamp(cut[:,None]-np.arange(0,201,20),imu,2,phase)-1,10:13].mean(1)
    accel=(acc-gravity[:,None]).clip(-35,35)
    geom=np.stack([(c-cut)/1000,expo/1000],axis=1)
    return [x.astype('f4') for x in (sx,cx,p,rob,nom,accel,geom)]
def available_counts(r,c,expo,profile):
    imu,poll,enc,force,phase=profile
    start=c-expo/2;end=c+expo/2
    def counts(t,arrival):
        # Exposure (open,close]; same convention for sensor measurement and packet receipt.
        started=np.searchsorted(t,start,'right');closed=np.searchsorted(t,end,'right')
        delivered=np.searchsorted(arrival,end,'right');early=np.searchsorted(arrival,start,'right')
        return (closed-started,np.maximum(0,delivered-started),np.maximum(0,np.minimum(started,delivered)-early),delivered-early)
    items=[]
    for per,delay in ((imu,2),(enc,6),(force,3)):
        tick=np.arange(phase%per,7001,per);tick=np.unique(np.r_[1,tick[tick>=1]]);items.extend(counts(tick,tick+delay))
    mt=np.arange(350)*20;arrival=mt+2
    if poll:
        sh=phase%poll;arrival=np.ceil((arrival-sh)/poll)*poll+sh
        keep=np.r_[arrival[1:]!=arrival[:-1],True];mt=mt[keep];arrival=arrival[keep]
    items.extend(counts(mt,arrival));p=r['packet']
    items.append(((end>=plan_clock(p,poll,phase))&(end<=p['end'])).astype(int))
    return np.column_stack(items).astype('i2')

def shards(split,aug=False):
    rng=np.random.default_rng(12801); rows=json.loads((ROOT/'routes.json').read_text())
    features=[[] for _ in range(7)];targets=[];meta=[]
    for r in rows:
        if r['split']!=split:continue
        obs,*_=route(r['key'])
        full=times(r);full=full[(full>=1350)&(full<=6750)]
        for idx,l in enumerate(LEADS):
            for rep in range(2 if aug else 1):
                if rep:
                    e=int(rng.choice([10,20,30,40]))
                    prof=(int(rng.choice(PERIODS)),int(rng.choice(CMD_PERIODS)),int(rng.choice([20,50])),int(rng.choice([10,50])),int(rng.integers(50)))
                else:e=20;prof=NOMINAL
                cs=full
                x=observation(r,cs,e,l,prof);out=relpose(obs,cs,TAU*e)
                for target,values in zip(features,x):target.append(values)
                targets.append(out);meta.extend((r['key'],int(v),l,e) for v in cs)
    folder=ROOT/'arrays_causal'/split;folder.mkdir(parents=True,exist_ok=True)
    for i,parts in enumerate(features):np.save(folder/f'x{i}.npy',np.concatenate(parts))
    np.save(folder/'y.npy',np.concatenate(targets))
    with (folder/'ids.csv').open('w') as f:
        f.write('route,center,lead,exposure\n')
        for k,t,l,e in meta:f.write(f'{k},{t},{l},{e}\n')
    print(split,len(meta),flush=True)
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:shards(s,s=='train')
