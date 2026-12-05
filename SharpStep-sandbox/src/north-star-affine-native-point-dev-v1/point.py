"""Один назначенный RGB-ориентир, периодический опрос и проверяемая попытка восстановления."""
import sys
from pathlib import Path
import cv2
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-causal-affine-tracker-dev-v1'))
from tracker import PointTracker

def assign(rgb,gray):
    # Fixed image region and exclusion of chromatic pixels; no physical scene labels.
    r,g,b=cv2.split(rgb)
    hi=cv2.max(cv2.max(r,g),b);lo=cv2.min(cv2.min(r,g),b)
    neutral=(cv2.subtract(hi,lo)<=28).astype('u1')
    neutral=cv2.erode(neutral,np.ones((9,9),'u1'));mask=np.zeros_like(gray)
    mask[55:160,142:326]=neutral[55:160,142:326]*255
    pts=cv2.goodFeaturesToTrack(gray,80,.045,6,mask=mask,blockSize=5)
    if pts is None:return None
    xy=pts[:,0]
    ix=min(range(len(xy)),key=lambda i:((xy[i,0]-238.3)**2+(xy[i,1]-107.5)**2,xy[i,1],xy[i,0]))
    return xy[ix].copy()

class Consumer:
    def __init__(self,affine):
        self.affine=affine;self.backend=None;self.template=None;self.last=None;self.initial_frame=None;self.previous=-1
    def eat(self,i,rgb):
        assert i>self.previous;self.previous=i
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        if self.template is None:
            p=assign(rgb,gray)
            if p is None:return dict(id=i,xy=None,mode='no_query',initial=None)
            self.template=cv2.getRectSubPix(gray,(23,23),tuple(p))
            self.last=p.copy();self.initial_frame=i;self.backend=PointTracker(gray,[p],affine=self.affine)
            return dict(id=i,xy=p.tolist(),mode='assigned',initial=i)
        if self.backend is not None:
            xy,valid,label=self.backend.advance(gray)
            if valid[0] and np.isfinite(xy[0]).all() and 0<=xy[0,0]<384 and 0<=xy[0,1]<216:
                self.last=xy[0].copy()
                return dict(id=i,xy=xy[0].tolist(),mode=str(label[0]),initial=self.initial_frame)
            self.backend=None
        # The only fallback searches for the initial observed patch on the current image.
        # Retry on/after loss at every incoming frame. No fresh named point is substituted.
        x,y=np.rint(self.last).astype(int)
        ax=max(0,x-35);bx=min(384,x+36);ay=max(0,y-35);by=min(216,y+36)
        if bx-ax>=23 and by-ay>=23:
            corr=cv2.matchTemplate(gray[ay:by,ax:bx],self.template,cv2.TM_CCOEFF_NORMED)
            _,m,_,ij=cv2.minMaxLoc(corr);u,v=ij
            other=corr.copy();other[max(v-4,0):v+5,max(u-4,0):u+5]=-1
            if m>=.90 and m-float(other.max())>=.08:
                p=np.array([ax+u+11,ay+v+11],dtype='f4')
                self.last=p;self.backend=PointTracker(gray,[p],affine=self.affine)
                return dict(id=i,xy=p.tolist(),mode='recovered',initial=self.initial_frame)
        return dict(id=i,xy=None,mode='lost',initial=self.initial_frame)
