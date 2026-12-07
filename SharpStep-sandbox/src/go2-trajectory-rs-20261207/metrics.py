import os
import numpy as np
from scipy.spatial.transform import Rotation
from camera import CENTRE,F
U,V=np.meshgrid(np.linspace(13,178,4),np.linspace(10,97,3))
RAYS=np.column_stack((np.ones(U.size),(CENTRE[0]-U.ravel())/F,(CENTRE[1]-V.ravel())/F))
POINTS=np.vstack([RAYS*z for z in (.45,.90,2.,5.)]).astype('f4')
METRICS=('rotation_deg','translation_mm','projection_px')
def pixel_path(pose):
    n=len(pose)
    r=Rotation.from_rotvec(pose[:,:,3:].reshape(-1,3)).as_matrix().reshape(n,-1,3,3).astype('f4')
    pts=(POINTS[None,None]-pose[:,:,:3,None].swapaxes(-1,-2))@r
    return -F*pts[:,:,:,1:]/pts[:,:,:,:1]
def mse(a,b):
    chunks=[]
    for i in range(0,len(a),128):
        p=a[i:i+128];t=b[i:i+128]
        ang=(Rotation.from_rotvec(p[:,:,3:].reshape(-1,3)).inv()*Rotation.from_rotvec(t[:,:,3:].reshape(-1,3))).magnitude().reshape(len(p),-1)
        rot=np.rad2deg(ang).__pow__(2).mean(1)
        tr=(1000*(p[:,:,:3]-t[:,:,:3]))**2
        proj=np.square(pixel_path(p)-pixel_path(t)).sum(-1).mean((1,2))
        chunks.append(np.column_stack((rot,tr.sum(-1).mean(1),proj)))
    return np.vstack(chunks)
def summary(families,a,b,root=True):
    ids=np.unique(families);A=np.stack([a[families==f].mean(0) for f in ids]);B=np.stack([b[families==f].mean(0) for f in ids])
    if root:A=np.sqrt(A);B=np.sqrt(B)
    A=np.atleast_2d(A.T).T;B=np.atleast_2d(B.T).T
    return summarize_means(A,B)
def summarize_means(A,B):
    a=A.mean(0);b=B.mean(0)
    boot=bootstrap(len(A))
    av=boot@A;bv=boot@B
    diff=av-bv
    pct=100*(1-bv/np.maximum(av,1e-14))
    ci=np.percentile(diff,[2.5,97.5],axis=0);p_ci=np.percentile(pct,[2.5,97.5],axis=0)
    return np.stack((a,b,a-b,*ci,100*(1-b/np.maximum(a,1e-14)),*p_ci),-1)
from functools import lru_cache
@lru_cache(maxsize=64)
def bootstrap(n):
    t=np.random.default_rng(789001).integers(n,size=(9999,n))
    return np.stack([(t==i).sum(1)/n for i in range(n)],1)
