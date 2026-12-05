"""Causal image-only tracking of named first-frame 2-D queries.

Each fit sees its own initial template, last state and the two arrived gray images.
Joint OpenCV calls batch independent translational LK queries for speed.
"""
import cv2
import numpy as np

LK=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
FIT=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,.0001)
RADIUS=11
CENTER=np.array([RADIUS,RADIUS],np.float32)

def inside(xy,image,margin):
    return (margin<=xy[0]<image.shape[1]-margin) and (margin<=xy[1]<image.shape[0]-margin)

class PointTracker:
    def __init__(self,image,queries,affine=True):
        assert image.ndim==2 and image.dtype==np.uint8
        self.image=image.copy()
        self.xy=np.array(queries,dtype=np.float32,copy=True).reshape(-1,2)
        self.valid=np.ones(len(self.xy),bool)
        self.affine=affine
        self.linear=np.tile(np.eye(2,dtype='f4'),(len(self.xy),1,1))
        self.template=[]
        if affine:
            for p in self.xy:
                t=cv2.getRectSubPix(image,(23,23),tuple(p)) if inside(p,image,RADIUS) else None
                self.template.append(t)

    def advance(self,image):
        assert image.dtype==np.uint8 and image.shape==self.image.shape
        labels=np.full(len(self.xy),'lost',dtype='U8')
        if not self.valid.any():
            self.image=image.copy()
            return self.xy.copy(),self.valid.copy(),labels
        last=self.xy[:,None].copy()
        tracked,ok,_=cv2.calcOpticalFlowPyrLK(self.image,image,last,None,**LK)
        back,ok_back,_=cv2.calcOpticalFlowPyrLK(image,self.image,tracked,None,**LK)
        self.valid &= ok.ravel().astype(bool)&ok_back.ravel().astype(bool)&(np.linalg.norm(back[:,0]-last[:,0],axis=1)<=2.)
        self.xy=tracked[:,0].copy()
        labels[self.valid]='lk'
        if self.affine:
            for i in np.flatnonzero(self.valid):
                p=self.xy[i];origin=np.rint(p).astype(int)
                if self.template[i] is None or not inside(origin,image,RADIUS):continue
                x,y=origin;crop=image[y-RADIUS:y+RADIUS+1,x-RADIUS:x+RADIUS+1]
                A=self.linear[i]
                seed=np.column_stack((A,CENTER+p-origin-A@CENTER)).astype('f4')
                try:
                    rho,M=cv2.findTransformECC(self.template[i],crop,seed,cv2.MOTION_AFFINE,FIT,None,3)
                except cv2.error:continue
                if not np.isfinite(rho) or rho<.85 or not np.isfinite(M).all():continue
                a=M[:,:2];candidate=origin+(a@CENTER+M[:,2]-CENTER)
                if not inside(candidate,image,0) or np.linalg.norm(candidate-p)>3. or np.linalg.det(a)<=0:continue
                s=np.linalg.svd(a,compute_uv=False)
                if s[0]>1.55 or s[-1]<.65:continue
                self.linear[i]=a;self.xy[i]=candidate;labels[i]='affine'
        self.image=image.copy()
        return self.xy.copy(),self.valid.copy(),labels
