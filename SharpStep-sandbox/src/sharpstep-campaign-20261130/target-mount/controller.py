"""Finite shutter-horizon two-axis speed control. No external hardware interfaces."""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
import osqp

DT=.001
LAG=10
ALPHA=1-np.exp(-2*np.pi*12*DT)
MAXV=np.deg2rad(180.)
MAXA=np.deg2rad(4000.)
LIMITS=np.deg2rad([30.,20.])
H=40
K=8

def angles(ray):
    return np.column_stack((np.arctan2(ray[:,1],ray[:,0]),np.arctan2(-ray[:,2],np.hypot(ray[:,0],ray[:,1]))))

def integrated(t0,t1,stamps,angular):
    """Body relative rotation from available samples by left-end ZOH, including partial intervals."""
    cuts=stamps[(stamps>t0+1e-12)&(stamps<t1-1e-12)]
    ts=np.r_[t0,cuts,t1]
    inds=np.searchsorted(stamps,ts[:-1]+1e-12,side='right')-1
    assert min(inds)>=0 and stamps[inds].max()<=t1+1e-12
    a=Rotation.identity()
    for delta,w in zip(np.diff(ts),angular[inds]):a=a*Rotation.from_rotvec(delta*w)
    return a

def command_target(cut,center,distance,stamps,angular,history,path,mode,apply=None,correction=None):
    """Only packet-eligible predicted relative poses and completed observations enter this routine."""
    assert stamps[-1]<=cut+1e-10
    (ta,a),(tb,b)=history
    assert tb+.011<=cut+1e-10
    ro=integrated(ta,tb,stamps,angular)
    va=(ro.inv().apply(a*distance)-b*distance)/(tb-ta)
    cur=integrated(tb,cut,stamps,angular)
    ray=cur.inv().apply(b*distance-va*(cut-tb));v=cur.inv().apply(va)
    clock=cut+(np.arange(H)+.5)*DT
    rates=np.broadcast_to(angular[-1],(H,3)).copy();speeds=np.broadcast_to(v,(H,3)).copy()
    def fill(p):
        r=Rotation.from_rotvec(p[:,3:]);dr=(r[:-1].inv()*r[1:]).as_rotvec()/.005
        dv=r[:-1].inv().apply(np.diff(p[:,:3],axis=0))/.005
        if mode=='mean':
            dr[:]=(r[0].inv()*r[-1]).as_rotvec()/.02;dv[:]=r[0].inv().apply(p[-1,:3]-p[0,:3])/.02
        return dr,dv
    if mode!='gyro':
        ix=np.floor((clock-(center-.01))/.005+1e-10).astype(int).clip(0,3)
        ok=clock>=center-.010-1e-12
        dr,dv=fill(path)
        rates[ok]=dr[ix[ok]];speeds[ok]=dv[ix[ok]]
        if correction is not None:
            dr,dv=fill(path+correction);mask=ok&(clock>=apply-1e-12)
            rates[mask]=dr[ix[mask]];speeds[mask]=dv[ix[mask]]
    rot=Rotation.from_rotvec(-rates*DT).as_matrix()
    rays=[ray]
    for rr,vv in zip(rot,speeds):rays.append(rr@(rays[-1]-vv*DT))
    return angles(np.array(rays))

def advance(q,v,command):
    aim=np.clip(command,-MAXV,MAXV)
    nv=v+np.clip((aim-v)*ALPHA,-MAXA*DT,MAXA*DT)
    nq=q+(nv+v)*DT*.5
    hit=np.abs(nq)>LIMITS
    return np.clip(nq,-LIMITS,LIMITS),np.where(hit,0.,nv)

def dynamics(q,v,old,decision):
    x=[q];vel=[v]
    for i in range(H):
        u=old[i] if i<LAG else decision[(i-LAG)//5]
        nv=v+(u-v)*ALPHA
        q=q+(nv+v)*DT*.5;v=nv
        x.append(q);vel.append(v)
    return np.array(x),np.array(vel)

@lru_cache(None)
def matrices(delta_us):
    h=np.arange(H+1)*DT
    t=delta_us*1e-6+(np.arange(48)+.5)/48*.020-.01
    eye=np.eye(K);zero=np.zeros(LAG);qb=[];vb=[]
    for col in eye:
        q,v=dynamics(0.,0.,zero,col);qb.append(q);vb.append(v)
    Q=np.array(qb).T;V=np.array(vb).T
    W=np.column_stack([np.interp(t,h,z) for z in Q.T])
    A=np.vstack((W-W.mean(0),np.sqrt(.015*48)*W.mean(0),np.sqrt(48)*.0004*eye))*1000
    limm=np.vstack((eye,Q[1:],V[1:],np.diff(V,axis=0)))
    return h,t,A,limm

def optimize(cut,center,target,q,v,old,locked=None):
    h,t,A,M=matrices(round((center-cut)*1e6))
    result=np.zeros((K,2));status=[]
    for ax in range(2):
        Q,V=dynamics(q[ax],v[ax],old[:,ax],np.zeros(K))
        desire=np.interp(t,h,target[:,ax]-Q)
        y=np.r_[desire-desire.mean(),np.sqrt(.015*48)*desire.mean(),np.zeros(K)]*1000
        offsets=np.r_[np.zeros(K),Q[1:],V[1:],np.diff(V)]
        lim=np.r_[np.full(K,MAXV),np.full(H,LIMITS[ax]),np.full(H,MAXV),np.full(H,MAXA*DT+1e-9)]
        lo=-lim-offsets;hi=lim-offsets
        if locked is not None:
            mask,commands=locked
            lo[:K][mask]=commands[mask,ax];hi[:K][mask]=commands[mask,ax]
        solver=osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(A.T@A),q=-A.T@y,A=sparse.csc_matrix(M),l=lo,u=hi,
                     verbose=False,eps_abs=1e-5,eps_rel=1e-5,max_iter=10000,adaptive_rho_interval=25,polish=False)
        sol=solver.solve()
        ok=sol.info.status.startswith('solved')
        if not ok:
            # Continuity-safe fall back to last issued bounded speed, superseded by explicit prefix if any.
            result[:,ax]=old[-1,ax]
            if locked is not None:result[mask,ax]=commands[mask,ax]
        else:result[:,ax]=sol.x
        if locked is not None:
            # Exact command mux for the protected prefix, including numerical QP tolerance.
            result[mask,ax]=commands[mask,ax]
        status.append(sol.info.status)
    return result,status
