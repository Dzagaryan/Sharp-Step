"""A full-rate camera that revisits the last accepted patch after a true forward/backward-LK rejection."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import cv2
import run as e
from tracking import MID,F,projected,rotation,track,LK
H=e.H
POL=('hold','cv','wide_cv','gyro_visual')
def assign(sharp,depth,object_ids,p,r):
    hh,ww=sharp.shape[:2];mask=np.zeros((hh,ww),'u1');mask[9:-9,9:-9]=255
    xy=cv2.goodFeaturesToTrack(cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY),maxCorners=96,qualityLevel=.02,minDistance=6,mask=mask)[:,0]
    x,y=np.rint(xy).astype(int).T
    d=depth[0,y,x]
    ray=np.column_stack((np.ones(len(d)),(MID-xy)/F))*d[:,None];world=ray@r[0].T+p[0]
    local=np.einsum('tnk,tkj->tnj',world[None]-p[:,None],r)
    uv=MID-F*local[:,:,1:]/np.maximum(local[:,:,:1],.1)
    xx,yy=np.moveaxis(np.rint(uv).astype(int),2,0)
    inside=(xx>=8)&(xx<ww-8)&(yy>=8)&(yy<hh-8)&(local[:,:,0]>.1)
    idx=(np.arange(len(p))[:,None],np.clip(yy,0,hh-1),np.clip(xx,0,ww-1))
    vis=inside&(abs(depth[idx]-local[:,:,0])<=.035+.03*local[:,:,0])
    material=vis&(object_ids[idx]==object_ids[0,y,x][None])
    return uv.astype('f4'),vis,material
def flow(a,b,old,seed,wide=False):
    opt=dict(LK,winSize=(21,21),maxLevel=4) if wide else LK
    u=old[:,None].astype('f4')
    v,fg,_=cv2.calcOpticalFlowPyrLK(a,b,u,seed[:,None].astype('f4'),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**opt)
    back,bg,_=cv2.calcOpticalFlowPyrLK(b,a,v,u.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**opt)
    ok=fg[:,0].astype(bool)&bg[:,0].astype(bool)&(np.linalg.norm(back[:,0]-old,axis=1)<=2.)
    return v[:,0],ok
def resume(policy,seq,t,initial,sens):
    nt=len(seq);n=len(initial);idx=np.arange(n)
    xy=np.full((nt,n,2),np.nan,'f4');xy[0]=initial
    last=np.zeros(n,'i4');previous=np.full(n,-1,'i4')
    attempted=np.zeros((nt,n),bool);returned=attempted.copy()
    cache={}
    def rot(k,j):
        if (k,j) not in cache:cache[k,j]=rotation(sens,t[k],t[j],False,None,'gyro')[0]
        return cache[k,j]
    for j in range(1,nt):
        current=idx[last==j-1]
        if len(current):
            v,ok=flow(seq[j-1],seq[j],xy[j-1,current],xy[j-1,current])
            won=current[ok];xy[j,won]=v[ok];previous[won]=last[won];last[won]=j
        if policy=='hold':continue
        for k in range(max(0,j-4),j):
            wants=idx[last==k]
            if not len(wants):continue
            old=xy[k,wants];guess=projected(old,rot(k,j)) if policy=='gyro_visual' else old.copy()
            for pk in np.unique(previous[wants]):
                if pk<0:continue
                ii=previous[wants]==pk;prev=xy[pk,wants[ii]]
                base=projected(prev,rot(pk,k)) if policy=='gyro_visual' else prev
                guess[ii]+=(old[ii]-base)*((t[j]-t[k])/(t[k]-t[pk]))
            v,good=flow(seq[k],seq[j],old,guess,wide=(policy=='wide_cv'))
            won=wants[good];attempted[j,wants]=True;returned[j,won]=True
            xy[j,won]=v[good];previous[won]=last[won];last[won]=j
    return xy,attempted,returned
def piece(key):
    dest=H/'natural'/'scores'/(key+'.json')
    if dest.exists():return
    rows=[];arrays={}
    with np.load(e.CORP/'motion'/(key+'.npz')) as z,np.load(e.CORP/'frames'/(key+'.npz')) as im:
        obs=im['blur_20ms'];sh=im['target'];depth=im['depth_z_m'];objects=im['object_id'];gy=e.sensors(z)
        for s in (38,98):
            ix=s+np.arange(12);ct=im['reference_s'][ix];p,r=e.poses(z,ct)
            truth,vis,mat=assign(sh[s],depth[ix],objects[ix],p,r)
            seq=e.grayscale(obs[ix]);trig=None
            for mode in POL:
                xy,at,ret=resume(mode,seq,ct,truth[0],gy)
                est=np.linalg.norm(xy-truth,axis=-1)/2
                valid=np.isfinite(est)
                if mode=='hold':
                    # First online failure, never an oracle tracking threshold.
                    bad=~valid
                    trig=np.where(bad.any(axis=0),np.argmax(bad,axis=0),12)
                per=[]
                for j0 in range(1,12):
                    ids=np.flatnonzero(trig==j0)
                    for i in ids:
                        prefix=np.s_[j0:min(12,j0+4),i]
                        tries=np.flatnonzero(ret[prefix])
                        if len(tries):
                            first=j0+tries[0];err=float(est[first,i]);v=bool(mat[first,i])
                        else:first=None;err=None;v=None
                        per.append(dict(i=int(i),j=j0,visible=bool(mat[j0,i]),has_future=j0<11,fully_observed=j0<=8,
                            first_return=first is not None,accurate=(v and err<=.75) if first is not None else False,
                            hidden_return=bool(first is not None and not v)))
                common=vis.all(axis=0)
                capped=np.clip(np.nan_to_num(est[-1],nan=2.),0,2)
                false_active=int((valid&~mat).sum());hidden=int((~mat).sum())
                rows.append(dict(start=s,mode=mode,total=len(truth[0]),visible_all=int(common.sum()),
                                 epe=float(capped[common].mean()) if common.any() else None,
                                 fully_accurate_pct=float(100*(valid&(est<=.75)).all(axis=0)[common].mean()) if common.any() else None,
                                 hidden_steps=hidden,emit_when_hidden=false_active,events=per))
                prefix=f'{s}_{mode}';arrays[prefix+'_xy']=xy;arrays[prefix+'_attempted']=at;arrays[prefix+'_returned']=ret
            arrays[f'{s}_truth']=truth;arrays[f'{s}_vis']=vis;arrays[f'{s}_mat']=mat;arrays[f'{s}_first_failure']=trig
    e.save_npz(H/'natural/traces'/(key+'.npz'),arrays);e.write_json(dest,dict(clip=key,rows=rows));print(key,flush=True)
def lane(job):
    core,rows=job;os.sched_setaffinity(0,{core})
    for r in rows:piece(r['clip_id'])
if __name__=='__main__':
    rows=e.all_specs('train');cores=(2,4,6,7)
    with ProcessPoolExecutor(len(cores)) as pool:list(pool.map(lane,[(c,rows[i::len(cores)]) for i,c in enumerate(cores)]))
