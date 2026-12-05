"""Causal local affine support for a fixed 2D query from the first noisy camera image."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

RUNS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNS / 'north-star-point-fusion-dev-v1'))
from fusion import FusionTracker, blend
from tracker import LK

WEIGHTS = json.loads((RUNS/'north-star-point-fusion-dev-v1/train/weights.json').read_text())


def support_indices(feature, query):
    indices = np.full((len(query),16), -1, dtype=int)
    for i, center in enumerate(query):
        delta = feature-center
        radius = np.linalg.norm(delta, axis=1)
        sectors = ((np.arctan2(delta[:,1],delta[:,0])+np.pi)*4/np.pi).astype(int)%8
        for sector in range(8):
            allowed = np.flatnonzero((radius>=4) & (radius<=34) & (sectors==sector))
            near = allowed[np.argsort(radius[allowed],kind='stable')[:2]]
            indices[i, 2*sector:2*sector+len(near)] = near
    return indices


def lk(image0, image1, source, seed=None):
    source = np.ascontiguousarray(source,dtype=np.float32).reshape(-1,1,2)
    initial = None if seed is None else np.ascontiguousarray(seed,dtype=np.float32).reshape(-1,1,2).copy()
    flag = 0 if seed is None else cv2.OPTFLOW_USE_INITIAL_FLOW
    xy, valid, _ = cv2.calcOpticalFlowPyrLK(image0,image1,source,initial,flags=flag,**LK)
    return xy[:,0],valid[:,0].astype(bool)


class SupportTracker:
    """Queries stay independent. The neighbor observations derive from the image, never other queries."""
    def __init__(self,image,queries):
        self.query = np.asarray(queries,dtype=np.float32).reshape(-1,2).copy()
        self.strong = FusionTracker(image,self.query,WEIGHTS)
        candidates=cv2.goodFeaturesToTrack(image,maxCorners=900,qualityLevel=.007,minDistance=4)
        feature=np.empty((0,2),np.float32) if candidates is None else candidates[:,0]
        self.indices=support_indices(feature,self.query)
        self.reference=image.copy()
        self.previous=image.copy()
        self.source=np.concatenate((self.query,feature),axis=0)
        self.last=self.source.copy()
        self.alive=np.ones(len(self.source),bool)
        self.n=len(self.query)
        # The padding indexes a real element but always carries zero weight.
        self.slot=np.maximum(self.n+self.indices,0)
        r=self.source[self.slot]-self.query[:,None,:]
        self.design=np.concatenate((np.ones((*r.shape[:2],1)),r),axis=2)
        self.spatial=np.exp(-np.sum(r*r,axis=2)/(2*18**2))*(self.indices>=0)
        self.eye=np.eye(3)*1e-9

    def fit(self,xy,reliable):
        d=self.design
        w0=self.spatial*reliable[self.slot]
        # Deltas make identity regularisation numerically stable in empty neighborhoods.
        movement=(xy[self.slot]-self.source[self.slot]).astype(float)
        w=w0
        for turn in range(4):
            weighted=d*w[:,:,None]
            a=np.swapaxes(d,1,2)@weighted
            b=np.swapaxes(weighted,1,2)@movement
            coeff=np.linalg.solve(a+self.eye,b)
            residual=np.linalg.norm(d@coeff-movement,axis=2)
            if turn!=3:
                w=w0*np.minimum(1.,.65/np.maximum(residual,1e-12))
        inlier=(residual<=.65)&(w0>0)
        n=inlier.sum(1)
        sectors=inlier.reshape(-1,8,2).any(2).sum(1)
        offset=d[:,:,1:]
        mean=np.sum(offset*inlier[:,:,None],axis=1)/np.maximum(n[:,None],1)
        centered=offset-mean[:,None]
        cov=np.swapaxes(centered,1,2)@(centered*inlier[:,:,None])/np.maximum(n[:,None,None],1)
        radius=np.linalg.eigvalsh(cov)[:,0]
        rms=np.sqrt((w*residual**2).sum(1)/np.maximum(w.sum(1),1e-12))
        linear=coeff[:,1:]+np.eye(2)
        singular=np.linalg.svd(linear,compute_uv=False)
        ok=(n>=6)&(sectors>=3)&(radius>=9)&(rms<=.65)&(np.linalg.det(linear)>0)&(singular[:,0]<=1.55)&(singular[:,1]>=.65)
        return self.query+coeff[:,0],ok,inlier

    def advance(self,image):
        if not self.n:
            return self.query.copy(),np.zeros(0,bool),{}
        xlk,valid,_=self.strong.translation.advance(image)
        xa,avalid,_=self.strong.affine.advance(image)
        base=blend(xlk,xa,avalid,WEIGHTS)
        seq,ok=lk(self.previous,image,self.last)
        seqback,bok=lk(image,self.previous,seq,self.last)
        self.alive &= ok & bok & (np.linalg.norm(seqback-self.last,axis=1)<=1.)
        anchor,aok=lk(self.reference,image,self.source,seq)
        back,a2=lk(image,self.reference,anchor,self.source)
        reliable=self.alive & aok & a2 & (np.linalg.norm(back-self.source,axis=1)<=1.) & (np.linalg.norm(seq-anchor,axis=1)<=3.)
        local,fit,inliers=self.fit(anchor,reliable)
        direct=reliable[:self.n] & (np.linalg.norm(local-anchor[:self.n],axis=1)<=1.)
        proposal=np.where(direct[:,None],.5*(local+anchor[:self.n]),local)
        use=valid & fit & (np.linalg.norm(proposal-base,axis=1)<=np.where(direct,2.,1.))
        result=np.where(use[:,None],.65*proposal+.35*base,base)
        self.last=seq
        self.previous=image.copy()
        diag=dict(lk=xlk,lk_valid=valid,affine=xa,affine_valid=avalid,fusion=base,
                  used=use,direct=direct,inliers=inliers,features=anchor,fit=fit)
        return result,valid,diag
