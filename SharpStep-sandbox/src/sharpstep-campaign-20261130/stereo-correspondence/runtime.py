"""Causal 12-frame GS20/50e stereo-window estimator. Output pose is expressed in initial optical axes."""
import cv2
import numpy as np
from rigstudy import HERE,optics,initialize,sixdof,module
from frontend import grid,combine,disparity
spatial=module('runtime_global_stereo_controls',HERE/'alternatives.py')

class Path:
    def __init__(self,xyz,p):
        self.xyz=xyz;self.p=p.copy();self.valid=np.ones(len(p),bool)
    def advance(self,previous,image):
        ok=self.valid
        if not ok.any():return
        from rigstudy import geometry
        u=self.p[ok];p,good,_=cv2.calcOpticalFlowPyrLK(previous,image,u[:,None],None,**geometry.LK)
        back,bok,_=cv2.calcOpticalFlowPyrLK(image,previous,p,None,**geometry.LK);v=p[:,0]
        take=good.ravel().astype(bool)&bok.ravel().astype(bool)&(np.linalg.norm(back[:,0]-u,axis=1)<=1.)
        take&=(v>=3).all(1)&(v<[381,213]).all(1)
        ids=np.flatnonzero(ok);self.p[ids]=v;self.valid[ids[~take]]=False
    def pose(self):return sixdof(self.xyz[self.valid],self.p[self.valid])
def restore(raw):
    return cv2.cvtColor(optics.filter_rgb_exact(raw,50,20),cv2.COLOR_RGB2GRAY)

class StereoWindow:
    def __init__(self,domain='grid',mode='chain'):
        if domain not in ('orb','grid','global') or mode not in ('direct','chain'):
            raise ValueError('Unknown stereo geometry')
        self.domain,self.mode=domain,mode
        self.i=0
        self.previous=self.first=self.middle=self.to_mid=None

    def push(self,left_raw,right_raw=None):
        """Supply ordered GS20 frames from 50 e−/8 ms, RGB8 384×216. Right expected at 0 and optionally 5."""
        i=self.i
        if i>=12:
            raise ValueError('Window complete; initialize a new instance.')
        if left_raw.dtype!=np.uint8 or left_raw.shape!=(216,384,3):
            raise ValueError('Expected one full left RGB8 frame.')
        if i==0 and right_raw is None:
            raise ValueError('Initial stereo pair is required.')
        if right_raw is not None and (i not in (0,5) or right_raw.shape!=left_raw.shape or right_raw.dtype!=np.uint8):
            raise ValueError('Unexpected right observation.')
        gray=restore(left_raw)
        if i:
            self.first.advance(self.previous,gray)
            if self.middle is not None:self.middle.advance(self.previous,gray)
        if i==0 or i==5 and self.mode=='chain' and right_raw is not None:
            rimage=restore(right_raw)
            base=initialize(gray,rimage)
            if self.domain=='global':
                feature=cv2.goodFeaturesToTrack(gray,maxCorners=672,qualityLevel=.014,minDistance=4,blockSize=5)
                corners=feature[:,0] if feature is not None else np.empty((0,2),'f4')
                pair=spatial.union(base,spatial.extra_from(gray,rimage,corners,*disparity(gray,rimage)))
            else:
                pair=grid(gray,rimage,base) if self.domain=='grid' else base
            if i==0:self.first=Path(*pair)
            else:
                self.to_mid=self.first.pose();self.middle=Path(*pair)
        self.previous=gray;self.i+=1
        if i!=11:return None
        direct=self.first.pose()
        if self.middle is None:
            return dict(**direct,path='direct' if direct['ok'] else 'failed')
        chain=combine(self.to_mid,self.middle.pose())
        if chain['ok']:return dict(**chain,path='chain')
        return dict(**direct,path='direct_fallback' if direct['ok'] else 'failed')
