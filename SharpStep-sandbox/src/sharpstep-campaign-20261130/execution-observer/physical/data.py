"""Receive-only features and a separately evaluated physical STIM/TSIF target."""
from pathlib import Path
import os,sys,time,json
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
HERE=Path(__file__).resolve().parent;LEGACY=HERE.parents[1]/'physical-twist-forecast'
sys.path.insert(0,str(LEGACY))
from signals import DES,C,grand,history,read_tar,G,OPT_FROM_FLU,write,read,digest
CUTS=(5,10,20,40,60)
def camera_velocity(s,query):
    imu,gi,ai=history(s['it'],s['irx'],s['iv'],query,s['age_imu'])
    sp,gs,sa=history(s['st'],s['srx'],np.c_[s['v'],s['w']],query,s['age_state'])
    cam=s['basefromcam'].inv()
    linear=cam.apply((sp[...,:3]+np.cross(sp[...,3:],s['lever'])).reshape(-1,3)).reshape(sp[...,:3].shape)
    omega=cam.apply(imu[...,:3].reshape(-1,3)).reshape(linear.shape)
    return np.concatenate((linear,omega),-1),gi&gs,np.maximum(ai,sa)
def propagate(tw,step):
    n=len(tw);rot=R.identity(n);p=np.zeros((n,3))
    for v in tw.transpose(1,0,2):
        inc=R.from_rotvec(v[:,3:]*step/2);p+=(rot*inc).apply(v[:,:3]*step)
        rot=rot*(inc*inc)
    return np.c_[p,rot.as_rotvec()]
def inputs(s,t,old,u,uolder,cut):
    end=t+(cut-5)*.001
    hist=end[:,None]+np.array([-.10,-.05,-.02,0])
    imu,gi,ai=history(s['it'],s['irx'],s['iv'],hist,s['age_imu'])
    prop,gs,ass=history(s['st'],s['srx'],s['prop'],hist,s['age_state'])
    speed,gv,_=history(s['st'],s['srx'],np.c_[s['v'],s['w']],hist,s['age_state'])
    steps=np.minimum(t[:,None]+np.arange(-20,80,5)*.001,end[:,None])
    tw,good,age=camera_velocity(s,steps)
    last,lastok,_=camera_velocity(s,end[:,None])
    integ=propagate(tw,.005);const=propagate(last,.100)
    base=np.column_stack([imu.reshape(len(t),-1),prop.reshape(len(t),-1),speed.reshape(len(t),-1),old,integ])
    valid=gi.all(1)&gs.all(1)&gv.all(1)&good.all(1)&lastok[:,0]
    # Eligibility and audit are per event; no value after the sensor-specific read bound has been used.
    ix=np.searchsorted(s['irx'],hist,'right')-1;js=np.searchsorted(s['srx'],hist,'right')-1
    max_stamp=np.maximum(s['irx'][ix[:,-1].clip(0)],s['srx'][js[:,-1].clip(0)])
    assert np.all(max_stamp[valid]<=end[valid]+1e-10)
    return dict(x=base.astype('f4'),integrated=integ.astype('f4'),constant=const.astype('f4'),max_source_stamp=max_stamp,age_imu_ms=ai[:,-1]*1000,age_state_ms=ass[:,-1]*1000),valid
def truth(s,t,name):
    f=C/'grandtour-exposure'/name
    c,cm=read_tar(f,'hdr_front',['timestamp']);si,st=read_tar(f,'stim320_imu',['timestamp','ang_vel'])
    tt=st['timestamp']-cm['timestamp'][0];dt=np.diff(tt);assert (dt>0).all()
    # Author-calibrated transform and independent integration follow second_imu.enhanced.
    orient=R.from_matrix(OPT_FROM_FLU.T@G(c['transform'])[:3,:3]@G(si['transform'])[:3,:3].T)
    w=orient.apply(st['ang_vel']);inc=R.from_rotvec(.5*(w[:-1]+w[1:])*dt[:,None]).as_matrix()
    mats=np.empty((len(w),3,3));mats[0]=np.eye(3)
    for i,inc_i in enumerate(inc):mats[i+1]=mats[i]@inc_i
    ix=t[:,None]+[-.020,.080]
    j=(np.searchsorted(tt,ix,'right')-1).clip(0,len(tt)-2);gap=np.r_[0,np.cumsum(dt>.006)]
    ok=(ix[:,0]>=tt[0])&(ix[:,-1]<tt[-1])&(gap[j[:,-1]+1]==gap[j[:,0]])
    h=(ix-tt[j])[...,None];ea=w[j]*h+.5*(w[j+1]-w[j])/dt[j,None]*h**2
    angles=R.from_matrix(mats[j].reshape(-1,3,3))*R.from_rotvec(ea.reshape(-1,3))
    dr=(angles[::2].inv()*angles[1::2]).as_rotvec()
    pt=s['pt'];up=np.searchsorted(pt,ix);j=up.clip(1,len(pt)-1)
    g=np.r_[0,np.cumsum(np.diff(pt)>s['span'])]
    ok&=(up[:,0]>0)&(up[:,-1]<len(pt))&(g[j[:,0]-1]==g[j[:,-1]])
    x=ix.clip(pt[0],pt[-1]);rot=Slerp(pt,s['pr'])(x.ravel())
    base=np.column_stack([np.interp(x.ravel(),pt,y) for y in s['pos'].T]);cam=base+rot.apply(s['lever'])
    delta=(rot[::2]*s['basefromcam']).inv().apply(cam[1::2]-cam[::2])
    return np.c_[delta,dr].astype('f4'),ok
def build(name,split):
    s=grand(name);ct=s['ct'];cmd=s['cmd'];ids=np.flatnonzero(np.diff(ct)<=.200)+1
    old=cmd[ids-1];u=cmd[ids];delta=u-old;ch=(np.abs(delta)>=.1).any(1)
    all_adj=len(ids);all_ch=int(ch.sum())
    if split=='holdout':ids=ids[ch];old=old[ch];u=u[ch];delta=delta[ch];ch=ch[ch]
    t=ct[ids];olderok=(ids>=2)&(ct[ids-1]-ct[(ids-2).clip(0)]<=.200);older=np.where(olderok[:,None],cmd[(ids-2).clip(0)],old)
    fut=ct[np.minimum(ids+1,len(ct)-1)]-t;fut[ids+1==len(ct)]=np.inf
    nx=np.flatnonzero(np.r_[False,(np.abs(np.diff(cmd,axis=0))>=.1).any(1)])
    k=np.searchsorted(nx,ids,'right');nextch=np.full(len(ids),np.inf)
    if len(nx):nextch[k<len(nx)]=ct[nx[k[k<len(nx)]]]-t[k<len(nx)]
    y,vy=truth(s,t,name);ok=vy.copy();per={};rec={}
    for cut in CUTS:
        d,v=inputs(s,t,old,u,older,cut);per[cut]=dict(eligible=int((v&vy).sum()),sensor_eligible=int(v.sum()));rec[cut]=d;ok&=v
    dest=HERE/'derived'/name;dest.mkdir(parents=True,exist_ok=True)
    for cut,d in rec.items():np.savez(dest/f'{cut}.npz',**{k:v[ok] for k,v in d.items()})
    np.savez(dest/'events.npz',id=ids[ok],t=t[ok],old=old[ok],u=u[ok],older=older[ok],olderok=olderok[ok],changed=ch[ok],axis=(np.abs(delta[ok])>=.1),target=y[ok],next_packet_s=fut[ok],next_change_s=nextch[ok])
    source=read(LEGACY/'derived'/name/'source.json')
    meta=dict(split=split,all_messages=len(ct),neighboring_published=all_adj,neighboring_changes=all_ch,candidates=len(ids),available_target=int(vy.sum()),per_cut=per,eligible=int(ok.sum()),changed=int(ch[ok].sum()),axis_counts=(np.abs(delta[ok])>=.1).sum(0).tolist(),missing_second_prior=int((~olderok[ok]).sum()),label_stim_sha=digest(C/'grandtour-exposure'/name/'stim320_imu.tar'),other_streams_sha=source['files'],max_sensor_src_minus_guarded_cut_ms={cut:float(np.max((d['max_source_stamp'][ok]-t[ok]-(cut-5)*.001)*1000)) if ok.any() else None for cut,d in rec.items()})
    write(dest/'manifest.json',meta);print(split,name,len(ids),ok.sum(),ch[ok].sum(),flush=True)
if __name__=='__main__':
    split=sys.argv[1]
    for name in DES['grandtour'][split]:
        if not (HERE/'derived'/name/'manifest.json').exists():build(name,split)
