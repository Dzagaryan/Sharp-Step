"""Fixed work budget for directly shooting the constrained pan/tilt model."""
import numpy as np
from numba import njit
from controller import ALPHA,DT,MAXA,MAXV,LIMITS
LAG=15

@njit(cache=True)
def residual(u,angle,velocity,queue,goal,center_ms,stop):
    x=np.zeros(41);x[0]=angle
    for i in range(40):
        cmd=queue[i] if i<LAG else u[(i-LAG)//5]
        dv=min(MAXA*DT,max(-MAXA*DT,(cmd-velocity)*ALPHA))
        v2=velocity+dv
        nq=x[i]+.5*DT*(v2+velocity)
        if abs(nq)>stop:
            nq=min(stop,max(-stop,nq));v2=0.
        x[i+1]=nq;velocity=v2
    er=np.empty(48)
    for i in range(48):
        t=center_ms-10+(i+.5)*20/48
        j=int(np.floor(t));alpha=t-j
        er[i]=(1-alpha)*(x[j]-goal[j])+alpha*(x[j+1]-goal[j+1])
    mean=er.mean();y=np.empty(57);y[:48]=er-mean;y[48]=np.sqrt(.015*48)*mean
    y[49:]=np.sqrt(48)*.0004*u
    return y*1000.

@njit(cache=True)
def optimize_fast(target,q,v,old,center_ms,mask,locked):
    result=np.empty((8,2))
    for ax in range(2):
        u=np.ones(8)*old[-1,ax]
        for j in range(8):
            if mask[j]:u[j]=locked[j,ax]
        for it in range(5):
            y=residual(u,q[ax],v[ax],old[:,ax],target[:,ax],center_ms,LIMITS[ax])
            score=y@y;J=np.zeros((57,8))
            for j in range(8):
                if mask[j]:continue
                uc=u.copy();uc[j]+=.0001
                J[:,j]=(residual(uc,q[ax],v[ax],old[:,ax],target[:,ax],center_ms,LIMITS[ax])-y)/.0001
            step=np.linalg.solve(J.T@J+np.eye(8)*.2,J.T@y)
            best=u.copy();bestval=score
            for scale in (1.,.5,.25,.125):
                test=np.minimum(MAXV,np.maximum(-MAXV,u-scale*step))
                for j in range(8):
                    if mask[j]:test[j]=locked[j,ax]
                z=residual(test,q[ax],v[ax],old[:,ax],target[:,ax],center_ms,LIMITS[ax]);val=z@z
                if val<bestval:bestval=val;best=test
            u=best
            if score-bestval<1e-8:break
        result[:,ax]=u
    return result
