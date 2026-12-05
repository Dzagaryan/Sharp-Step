"""Stereo initialization, FB-LK tracking and 6DoF PnP; this module receives no reference poses."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import K,RIG,geometry

def initialize(first,right):
    return geometry.landmarks(first,right,RIG)

def estimate(seq,anchors):
    xyz,uv=anchors
    n=len(xyz);counts=[]
    for prev,cur in zip(seq,seq[1:]):
        if len(uv):
            nxt,good,_=cv2.calcOpticalFlowPyrLK(prev,cur,uv[:,None],None,**geometry.LK)
            back,ok,_=cv2.calcOpticalFlowPyrLK(cur,prev,nxt,None,**geometry.LK)
            uv1=nxt[:,0]
            take=good[:,0].astype(bool)&ok[:,0].astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<=1.)
            take&=np.all((uv1>=3)&(uv1<RIG['size']-3),axis=1)
            xyz,uv=xyz[take],uv1[take]
        counts.append(len(uv))
    solved=sixdof(xyz,uv)
    return dict(initial=n,track_counts=counts,**solved)

def sixdof(xyz,uv):
    result=geometry.pnp(xyz,uv,K,RIG['size'])
    if result['ok']:
        cv2.setRNGSeed(7123)
        good,r,v,idx=cv2.solvePnPRansac(xyz,uv.astype('f8'),K,None,iterationsCount=150,
                                        reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        assert good and len(idx)==result['inliers']
        ii=idx.ravel()
        r,v=cv2.solvePnPRefineLM(xyz[ii],uv[ii].astype('f8'),K,None,r,v)
        R=Rotation.from_rotvec(r.ravel()).inv()
        np.testing.assert_allclose(R.as_rotvec(),result['orientation'],rtol=0,atol=1e-10)
        result['translation']=(-R.apply(v.ravel())).tolist()
    else:result['translation']=None
    return result
