import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from modules import ev,previous,build

Y,X=np.indices((216,384),dtype='f4')
GRID=np.dstack((X,Y));HOM=np.dstack((GRID,np.ones_like(X)))

def attitude(t,w,query):
    query=np.atleast_1d(query).astype(float)
    a=np.searchsorted(t,query.min(),'right')-1
    b=np.searchsorted(t,query.max(),'right')
    tt=t[a:b];ww=w[a:b]
    if a<0 or not len(tt) or np.max(np.diff(tt),initial=0)>.009:
        raise ValueError('IMU gap over the requested interval')
    inc=Rotation.from_rotvec(ww[:-1]*np.diff(tt)[:,None]).as_matrix() if len(tt)>1 else []
    Q=np.empty((len(tt),3,3));Q[0]=np.eye(3)
    for i,R in enumerate(inc):Q[i+1]=Q[i]@R
    ids=np.searchsorted(tt,query,'right')-1
    return Rotation.from_matrix(Q[ids])*Rotation.from_rotvec((query-tt[ids])[:,None]*ww[ids])


def guidance(clock,w,stamp,K,ms,rowmap=None):
    rays=HOM@np.linalg.inv(K).T
    if rowmap is None:
        t=np.array([stamp-ms/1000,stamp])
        r=attitude(clock,w,t)
        R=(r[0].inv()*r[1]).as_matrix()
        new=(rays@R.T)@K.T
    else:
        rows,ids=np.unique(rowmap,return_inverse=True)
        mid=stamp+(rows-640)*.000025;lo,hi=mid-ms/2000,mid+ms/2000
        A=attitude(clock,w,np.r_[lo,hi]);n=len(lo)
        R=(A[:n].inv()*A[n:]).as_matrix()
        new=np.einsum('nij,nj->ni',R[ids.ravel()],rays.reshape(-1,3)).reshape(216,384,3)@K.T
    xy=new[:,:,:2]/new[:,:,2:]
    return np.rint(np.clip(128+12*(xy-GRID),0,255)).astype('u1')


def sequence(images,stamps,clock,w,K,light,ms,bank,rowmap=None):
    raw=np.ascontiguousarray(images)
    photos=np.stack([previous.optics.filter_rgb_exact(a,light,ms) for a in raw])
    four=np.stack(build(photos,light*ms/8)['four'])
    gs=np.stack([guidance(clock,w,t,K,ms,rowmap) for t in stamps])
    obs=np.concatenate((raw,photos,four,gs),axis=3)
    v=ev.output(bank,obs,light,ms)
    return {'raw':raw,'photon':photos,'four':four,**v}
