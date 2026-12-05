"""Single-frame photometric / motion-aware AE. Candidate raw bytes are accessed only after an exposure decision."""
from pathlib import Path
import hashlib
import json
import sys
import cv2
import numpy as np
from capture_hdr import H,P,S,MS,read,decoded,lum,LIGHTS,F
from controller import measured_rotation,MID
sys.path.insert(0,str(H.parents[1]/'sharpstep-campaign-20261128/fast-imu'))
import motion
from motion_pilot import projected_pixels
cv2.setNumThreads(1)
KIN=read(H.parent/'preview-readout/response.json')['from_onset_ms'];AGE=np.array([int(k) for k in KIN]);A=np.array(list(KIN.values()))
K=np.array([[191.5,-F,0.],[107.5,0.,-F],[1.,0.,0.]])
def kin(dt):
    return np.array([np.interp(dt*1000,AGE,a,left=0.) for a in A.T])
def motion_at(data,pkt,old_u,center,cut):
    head,reg,gains=MODELS;cc=np.array([center]);tt=np.array([cut])
    ready=motion.features(data,cc,tt,'fast');foundation=motion.sensor(ready,head,gains)
    current=data['imu'][np.searchsorted(data['time_s'],cut+1.e-9,'right')-1,:3]
    b=pkt['packet']['apply_sim_s'];u=pkt['packet']['yaw_rad_s']
    prior_u=u if cut>=b-1.e-9 else 0.;true_u=u if cut>=pkt['sim_s']-1.e-9 else prior_u
    bad=0. if np.isclose(u,old_u,atol=.01) else (-old_u if abs(u)<.01 else old_u)
    if cut>=b-1e-9 or cut<pkt['sim_s']-1e-9:bad=prior_u
    def trajectory(dose):
        msg=dict(pkt,packet=dict(pkt['packet'],yaw_rad_s=dose));z=motion.plan_features(cc,tt,ready[2],msg)
        return (foundation+motion.evaluate_head(z,reg))[0]
    return {k:dict(traj=trajectory(v),u=v) for k,v in [('sensor',prior_u),('plan',true_u),('wrong',bad)]}
def observed_history(frames,times,settings,uv,center):
    # Three independent raw observations are sufficient to fit 100 Hz phase when the cadence is 30 Hz.
    # Retain the high / dark illumination variation using a radiance percentile, with a 16% upper bound on extrapolation outside observed levels.
    values=[]
    for f,(ms,g) in zip(frames,settings):
        y=lum(decoded(f,ms,g));values.append(float(np.percentile(y[::4,::4],75)))
    v=np.array(values);times=np.array(times);pred=float(v[-1])
    if len(v)>=3 and v.mean()>.01:
        reg=np.column_stack([np.ones(len(v)),np.sin(2*np.pi*100*times),np.cos(2*np.pi*100*times)])
        # 120 Hz aliases to a constant at this cadence and is covered by whole-period shutters.
        co=np.linalg.lstsq(reg,v,rcond=1.e-5)[0]
        future=np.array([1,np.sin(2*np.pi*100*center),np.cos(2*np.pi*100*center)])@co
        if np.std(v)/max(v.mean(),.01)>.035:pred=float(np.clip(future,.84*v.min(),1.16*v.max()))
    ms,g=settings[-1];y=lum(decoded(frames[-1],ms,g));y=cv2.GaussianBlur(y,(3,3),.75)
    return y*np.clip(pred/max(v[-1],.02),.6,1.6)
def shadow_project(y,data,source,center,cut,b,act):
    from scipy.spatial.transform import Rotation
    rr=measured_rotation(data['time_s'],data['imu'][:,:3],source,center,cut)
    if cut<b:
        rr=rr@Rotation.from_rotvec(kin(center-b)*act).as_matrix()
    M=K@rr.T@np.linalg.inv(K)
    return cv2.warpPerspective(y,M,(384,216),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def risk(y,trajectory,uv,blur):
    sharp=np.log1p(np.maximum(0,y));xx=int(np.clip(uv[0],24,359));yy=int(np.clip(uv[1],24,191));roi=np.s_[yy-24:yy+24,xx-24:xx+24]
    v=[]
    xy=2*projected_pixels(trajectory[None],1.)[0] if trajectory is not None else None
    for ms in MS:
        err=0.
        if blur:
            off=((np.arange(12)+.5)/12-.5)*ms/1000
            j=np.clip(np.searchsorted(motion.NODES,off,'right')-1,0,3);w=(off-motion.NODES[j])/.005
            q=xy[j]*(1-w[:,None,None])+xy[j+1]*w[:,None,None]
            sig=np.sqrt(np.var(q,axis=0).mean(0))
            bimg=cv2.GaussianBlur(y,(0,0),max(.04,float(sig[0])),sigmaY=max(.04,float(sig[1])))
        else:bimg=y
        scale=120.*ms/8
        for g in (1,4):
            lim=1200./(scale*g);expected=np.minimum(lim,bimg)
            variance=(np.maximum(expected,0)*scale+4+(1200./(255*g))**2/12)/scale**2
            loss=(np.log1p(expected)-sharp)**2+variance/(1+expected)**2
            # More weight on high-gradient pixels, with a specific monitored corner assigned the same pre-observed ROI.
            gr=np.abs(cv2.Sobel(sharp,cv2.CV_32F,1,0,ksize=3))+np.abs(cv2.Sobel(sharp,cv2.CV_32F,0,1,ksize=3))
            weight=1.+np.minimum(gr*2,3.)
            v.append(float(.85*np.average(loss,weights=weight)+.15*np.mean(loss[roi])))
    return v
def choices(data,pkt,old_u,history,times,settings,uv,center,cut):
    assert all(t+ms/2000+.008<=cut+1.e-8 for t,(ms,g) in zip(times,settings))
    forecast=motion_at(data,pkt,old_u,center,cut);b=pkt['packet']['apply_sim_s'];y=observed_history(history,times,settings,uv,center)
    out={}
    for name,entry in forecast.items():
        img=shadow_project(y,data,times[-1],center,cut,b,entry['u']);out[name]=int(np.argmin(risk(img,entry['traj'],uv,True)))
        if name=='sensor':out['photo']=int(np.argmin(risk(img,None,uv,False)))
    return out
MODELS=motion.load_heads()['fast','pre']
def run(spec):
    folder=H/'dev'/spec['clip_id'];dst=folder/'policies.json'
    if dst.exists():return
    parent=P/'confirmation/runs'/spec['clip_id']/'zero';pkt=motion.packet(parent);data=motion.load_streams(parent/'physics/trajectory.npz',0)
    old=spec['prefix_yaw_rad_s'];b=pkt['packet']['apply_sim_s'];cut=b-.02
    with np.load(folder/'prior.npz') as p:frames=p['frames'];times=p['centers'];uv=p['uv']
    with np.load(folder/'metrics.npz') as p:targets=p['center']
    with np.load(folder/'observed.npz') as p:raw=p['raw']
    out={}
    q=np.flatnonzero(times+.012<=cut+1.e-10)
    for l,name in enumerate(LIGHTS):
        pre=[frames[i,l] for i in q];past=list(times[q]);cfg=[(8.,1)]*len(pre)
        early=[choices(data,pkt,old,pre,past,cfg,uv[l],center,cut) for center in targets]
        rows={m:[a[m] for a in early] for m in early[0]}
        late_cut=targets[0]-max(MS)*.0005-.004
        ix=np.flatnonzero(times+.012<=late_cut+1e-9)
        hist=[frames[i,l] for i in ix];tm=list(times[ix]);setting=[(8.,1)]*len(ix)
        first=choices(data,pkt,old,hist,tm,setting,uv[l],targets[0],late_cut)
        assert first['sensor']==first['plan']
        for m in ('photo','sensor'):
            j=first[m];tg=targets[1];deadline=tg-max(MS)*.0005-.004
            nxt=choices(data,pkt,old,hist+[raw[l,0,j]],tm+[targets[0]],setting+[S[j]],uv[l],tg,deadline)
            assert nxt['sensor']==nxt['plan']
            rows['observed_'+m]=[j,nxt[m]]
        rows.update(uniform8=[2,2],short_long=[1,6],long_short=[6,1],grid_anti=[2,4])
        out[name]=rows
    dst.write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import os
    ss=read(P/'confirmation/design.json')['clips'][:36]
    def work(p):
        c,rows=p;os.sched_setaffinity(0,{c})
        for s in rows:run(s)
    with ProcessPoolExecutor(4) as ex:list(ex.map(work,[(c,ss[i::4]) for i,c in enumerate([2,4,6,7])]))
