"""Commit an image-only or inertial search band prior to the plan packet and carry its feature ID."""
import sys
import cv2
import numpy as np
from controller import H,read,F,MID,pose_query,frame_indices,view,images,visual_pair,angular,extra_yaw,measured_rotation,heads
def follow(a,b,xy):
    opt=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005))
    x=np.float32(xy).reshape(-1,1,2);y,ok,_=cv2.calcOpticalFlowPyrLK(a,b,x,None,**opt)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,y,None,**opt)
    keep=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm(back[:,0]-x[:,0],axis=1)<=1.5)
    return y[:,0].astype(float),keep
def context(s,source,tele,cut,current_yaw):
    onset=cut+.020;lock=onset-.065;end=onset+.035
    t,p,q=map(np.stack,zip(*source));tim,gyro,*_=map(np.stack,zip(*tele))
    assert t[-1]<=cut+1e-9 and tim[-1]<=cut+1e-9
    query=pose_query(t,p,q);cam=view(s,query,onset)
    jf,old,now=frame_indices(lock);last,previous,latest=frame_indices(cut)
    assert jf<last
    bank={j:images(cam,query,(j+.5)/30,j,s['scene_seed']+411223) for j in range(jf-1,last+1)}
    xy,past,valid=visual_pair(bank[jf-1],bank[jf]);ids=np.flatnonzero(valid)
    if not len(ids):ids=np.arange(len(xy))
    ii=int(ids[np.argmin(((xy[ids]-MID)**2).sum(1))])
    start=xy[ii:ii+1];oldxy=past[ii:ii+1];ratio=(end-now)/(now-old)
    target_cv=start+(start-oldxy)*ratio
    r0=measured_rotation(tim,gyro,old,now,lock);r1=measured_rotation(tim,gyro,now,end,lock)
    it=tim.searchsorted(lock+1e-10,'right')-1
    r1=r1@extra_yaw(now,end,lock,current_yaw-gyro[it,2])
    target_imu=angular(r1,start)+(start-angular(r0,oldxy))*ratio
    traj={jf:start};seen=True
    for j in range(jf+1,last+1):
        pred,ok=follow(bank[j-1],bank[j],traj[j-1]);traj[j]=pred;seen=seen and bool(ok[0])
    # The named world point comes from the preassigned feature, even when subsequent tracking is unavailable.
    return dict(lock=lock,anchor_s=now,old_s=old,index=ii,start=start,rois=dict(cv=target_cv[0].tolist(),imu=target_imu[0].tolist()),
        seen=seen,prev=traj[last-1],current=traj[last],bank=bank,last=last,anchor_id=jf)
def classify(s,cut,current_yaw,tele,ctx,packet):
    prev,cur=ctx['prev'],ctx['current'];last=ctx['last'];bank=ctx['bank']
    wp=np.array(s['command_waypoints']);vx=float(np.interp(cut,wp[:,0],wp[:,1]))
    out,meta=heads(dict(current_vx=vx),bank[last-1],bank[last],tele,cut,current_yaw,packet,(cur,prev,np.array([ctx['seen']])))
    return {k:cur[0,0]+v for k,v in out.items()},meta
