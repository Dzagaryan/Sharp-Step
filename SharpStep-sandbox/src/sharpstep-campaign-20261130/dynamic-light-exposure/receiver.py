"""Identical two-frame receiver for every electronic schedule, plus actual two-step landmark tracking."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import cv2
import numpy as np
from capture_hdr import H,P,read,LIGHTS,S,decoded,lum,log_lum,view,pose_query,score_pt,mirror_at,rays
from policies import K
from controller import measured_rotation,angular
cv2.setNumThreads(1)
def gray(raw,ms,gain):
    y=np.uint8(np.rint(np.clip(255*log_lum(decoded(raw,ms,gain)),0,255)))
    return cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(y)
def lk(prev,cur,a,guess):
    opts=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    p=np.float32(a).reshape(1,1,2);q,s,_=cv2.calcOpticalFlowPyrLK(prev,cur,p,np.float32(guess).reshape(1,1,2),**opts)
    rev,ss,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,p.copy(),**opts)
    return q[0,0].astype(float),bool(s[0,0] and ss[0,0] and np.linalg.norm(rev[0]-p[0])<=1.5)
def readings(raw,s):
    ms,g=s;scale=120*ms/8;rad=decoded(raw,ms,g)
    var=(rad*scale+4.+(1200./(255*g))**2/12)/scale**2
    sat=raw>=250
    return rad,var,sat
def apply(spec):
    k=spec['clip_id'];d=H/'dev'/k;dest=d/'receiver.npz'
    if dest.exists():return
    path=P/'confirmation/runs'/k/'zero'
    with np.load(path/'physics/trajectory.npz') as z:
        t=z['time_s'];imu=z['imu'][0,:,:3];q=pose_query(t,z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
    with np.load(d/'metrics.npz') as zz:center=zz['center'];b=float(zz['b']);boxes=zz['boxes']
    with np.load(d/'prior.npz') as z:
        a=int(z['selection'])-int(z['ids'][0]);initial=float(z['centers'][a]);uv=z['uv'];past=z['frames'][a]
    with np.load(d/'observed.npz') as z:raw=z['raw'];gt=np.float32(z['reference'])
    cam=view(spec,q,b);pc,rc=q(np.array([initial]));cam.paint(pc[0],rc[0]);world=(rays(uv)*mirror_at(cam.depth,uv)[:,None])@rc[0].T+pc[0]
    ref=[];v=[]
    for c in center:
        zz,vv=score_pt(world,cam,q,c);ref.append(zz);v.append(vv)
    ref,v=np.array(ref),np.array(v)
    fus=np.empty((4,8,8,2));track=np.empty((4,8,8,2,3))
    for l in range(4):
        gray0=gray(past[l],8,1);xs,ys,x1,y1=boxes[l,1];truth=log_lum(gt[l,1])
        for i,s1 in enumerate(S):
            rad1,var1,sat1=readings(raw[l,0,i],s1);prev=gray(raw[l,0,i],*s1)
            tcut=center[0]+s1[0]/2000
            r0=measured_rotation(t,imu,initial,center[0],tcut)
            xy,good=lk(gray0,prev,uv[l],angular(r0,uv[l:l+1])[0]);error1=float(np.linalg.norm(xy-ref[0,l])) if good and v[0,l] else 1e5
            for j,s2 in enumerate(S):
                tcut=center[1]+s2[0]/2000;rot=measured_rotation(t,imu,center[0],center[1],tcut);M=K@rot.T@np.linalg.inv(K)
                # All policies share calibrated per-color inverse-variance fusion with saturation and measured photometric change gating.
                w,h=384,216;pp=cv2.warpPerspective(rad1,M,(w,h));pv=cv2.warpPerspective(var1,M,(w,h))
                ps=cv2.warpPerspective(np.uint8(~sat1),M,(w,h),flags=cv2.INTER_NEAREST)>0
                cur,cv,sat2=readings(raw[l,1,j],s2);plausible=(np.abs(cur-pp)<.035+3*np.sqrt(pv+cv)) | (sat2&(pp>=cur*.83))
                avail=ps & plausible
                w1=avail/(pv+1.e-7);w2=np.where(sat2&avail,0.,1/(cv+1.e-7));fused=(pp*w1+cur*w2)/(w1+w2+1.e-12)
                x=(log_lum(fused)-truth)**2;fus[l,i,j]=[x.mean(),x[ys:y1,xs:x1].mean()]
                current=gray(raw[l,1,j],*s2)
                if good:
                    p2,ok=lk(prev,current,xy,angular(rot,xy[None])[0])
                else:
                    R=measured_rotation(t,imu,initial,center[1],tcut)
                    p2,ok=lk(gray0,current,uv[l],angular(R,uv[l:l+1])[0])
                er2=float(np.linalg.norm(p2-ref[1,l])) if ok and v[1,l] else 1e5
                track[l,i,j]=[[error1<=3,good and error1>3,min(2.,error1/2)],[er2<=3,ok and er2>3,min(2.,er2/2)]]
    np.savez_compressed(dest,fused=fus,track=track,target_uv=ref,visible=v)
def work(p):
    c,ss=p;os.sched_setaffinity(0,{c})
    for s in ss:apply(s)
if __name__=='__main__':
    specs=read(P/'confirmation/design.json')['clips'][:36];cores=[2,4,6,7]
    with ProcessPoolExecutor(4) as ex:list(ex.map(work,[(c,specs[i::4]) for i,c in enumerate(cores)]))
