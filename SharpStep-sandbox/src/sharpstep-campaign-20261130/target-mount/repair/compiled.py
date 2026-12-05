"""Causal feature gather and first/last node prediction for shutter mean rate."""
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
@njit(cache=True)
def exp3(v):
    x,y,z=v;th=np.sqrt(v@v)
    cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    a=1.-th*th/6 if th<1e-6 else np.sin(th)/th
    b=.5-th*th/24 if th<1e-6 else (1.-np.cos(th))/(th*th)
    return np.eye(3)+a*cross+b*(cross@cross)
@njit(cache=True)
def log3(r):
    a=np.arccos(min(1.,max(-1.,(np.trace(r)-1)*.5)))
    c=.5 if a<1e-6 else a/(2*np.sin(a));return c*np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])
@njit(cache=True)
def integ(ts,gyro,ta,tb):
    i=np.searchsorted(ts,ta+1e-12,side='right')-1;now=ta;r=np.eye(3)
    while now<tb-1e-12:
        nxt=tb if i==len(ts)-1 else min(tb,ts[i+1])
        r=r@exp3(gyro[i,:3].astype(np.float64)*(nxt-now));now=nxt;i+=1
    return r
@njit(cache=True)
def idxs(ts,cut,lags,delay,stride):
    idx=np.empty(len(lags),np.int64);age=np.empty(len(lags))
    for j in range(len(idx)):
        tgt=cut-lags[j];k=np.searchsorted(ts,tgt-delay+1e-12,side='right')-1;k-=k%stride
        idx[j]=k;age[j]=tgt-ts[k]
    return idx,age
@njit(cache=True)
def make_x(ts,imu,joint,foot,cut):
    ui,ua=idxs(ts,cut,np.array([0.,.005,.010,.020,.040,.080,.120,.200]),0.,1)
    ji,ja=idxs(ts,cut,np.array([0.,.020,.040,.080,.120]),.020,4)
    fi,fa=idxs(ts,cut,np.array([0.,.020,.040,.080,.120]),.005,2)
    a=imu[ui].astype(np.float64);b=joint[ji].astype(np.float64);c=np.clip(foot[fi].astype(np.float64),0.,200.)
    # Differences in the archive are computed at the stored telemetry precision.
    db=(b[1:,:12]-b[:-1,:12]).astype(np.float32).astype(np.float64)
    dc=(c[1:]-c[:-1]).astype(np.float32).astype(np.float64)
    return np.concatenate((a.ravel(),ua,b.ravel(),ja,db.ravel(),c.ravel(),fa,dc.ravel())),a[0,:3]
def parameters(head):
    b,p,g=head
    ids=np.r_[0:6,24:30];W=(b['weight'][:,ids]/b['scale'][:,None])*np.tile(g,2)
    intercept=b['bias'][ids]*np.tile(g,2)-b['mean']@W
    X=p['weight'][:,ids]/p['scale'][:,None];pcb=p['bias'][ids]-p['mean']@X
    return [np.ascontiguousarray(k) for k in (W,intercept,X,pcb)]
@njit(cache=True)
def head_and_ray(ts,imu,joint,foot,cut,center,nominal,tobs,bear,W,bias,P,pbias,receipt,tapply,tend,yaw):
    x,omega=make_x(ts,imu,joint,foot,cut);base=x@W+bias
    base[3:6]-=.010*omega;base[9:12]+=.010*omega
    times=center+np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])
    pv=(times>=tapply-1e-12)&(times<tend-1e-12)
    dx=np.zeros(12)
    if cut>=receipt-1e-12:dx=(pv.astype(np.float64)*(yaw-omega[2]))@P+pbias
    ra=integ(ts,imu,tobs[0],tobs[1]);rb=integ(ts,imu,tobs[1],cut)
    av=(ra.T@bear[0]*nominal-bear[1]*nominal)/(tobs[1]-tobs[0])
    ray=rb.T@(bear[1]*nominal-av*(cut-tobs[1]));vis=rb.T@av
    return base,dx,omega,ray,vis
@njit(cache=True)
def horizon(base,delta,omega,ray,v,cut,center,apply):
    stepR=np.empty((3,3,3));vel=np.empty((3,3))
    stepR[0]=exp3(-.001*omega);vel[0]=v
    for i in range(2):
        p=base+i*delta;r0=exp3(p[3:6]);r1=exp3(p[9:12])
        stepR[i+1]=exp3(-.001*log3(r0.T@r1)/.020);vel[i+1]=r0.T@(p[6:9]-p[:3])/.020
    out=np.empty((41,2))
    for i in range(41):
        out[i,0]=np.arctan2(ray[1],ray[0]);out[i,1]=np.arctan2(-ray[2],np.hypot(ray[0],ray[1]))
        t=cut+(i+.5)*.001;k=0 if t<center-.010-1e-12 else 1 if t<apply-1e-12 else 2
        ray=stepR[k]@(ray-.001*vel[k])
    return out
