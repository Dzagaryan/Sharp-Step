"""One designated target. Coordinates use only current pixels and accepted history."""
import cv2
import numpy as np
CENTRE=np.array([191.5,107.5],dtype="f4")
PARAMS=dict(winSize=(15,15),maxLevel=2,criteria=(3,24,.01))
def inside(xy,margin=1):
    return bool((xy>=[margin,margin]).all() and (xy<=[383-margin,215-margin]).all())
class Tracker:
    def __init__(self,point,variant):
        self.xy=np.asarray(point,dtype="f4");self.variant=variant
        self.last=None;self.anchor=None;self.first=None;self.dead=False;self.velocity=np.zeros(2,dtype="f4")
        self.at=-1;self.clock=0
    def search(self,im):
        r=9;elapsed=max(1,self.clock-self.at)
        guess=(self.xy+self.velocity*min(elapsed,3)).clip([r,r],[383-r,215-r])
        radius=min(54,14+7*elapsed)
        x,y=np.rint(guess).astype(int);left=max(0,x-radius-r);top=max(0,y-radius-r)
        area=im[top:min(216,y+radius+r+1),left:min(384,x+radius+r+1)]
        matches=[]
        for patch in (self.anchor,self.first):
            if patch.std()<2:
                continue
            response=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
            _,peak,_,pos=cv2.minMaxLoc(response)
            xx,yy=pos;rr=response.copy()
            rr[max(0,yy-3):yy+4,max(0,xx-3):xx+4]=-1
            if peak>.60 and peak-float(rr.max())>.035:
                matches.append((peak,np.array([left+xx+r,top+yy+r],dtype="f4")))
        return max(matches,key=lambda v:v[0])[1] if matches else None
    def optical(self,im):
        if self.last is None:
            return None
        if self.variant in ("group","recover_group"):
            offsets=np.array([[0,0],[4,0],[0,4],[-4,0],[0,-4],[4,4],[-4,-4],[4,-4],[-4,4]],dtype="f4")
        else:
            offsets=np.zeros((1,2),dtype="f4")
        source=(self.xy+offsets).reshape(-1,1,2)
        q,ok,_=cv2.calcOpticalFlowPyrLK(self.last,im,source,None,**PARAMS)
        back,ok2,_=cv2.calcOpticalFlowPyrLK(im,self.last,q,None,**PARAMS)
        live=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm(back-source,axis=2)[:,0]<2.)
        if len(offsets)==1:
            return q[0,0] if live[0] and inside(q[0,0]) else None
        if live.sum()<3:
            return None
        flow=(q-source)[:,0];v=np.median(flow[live],axis=0)
        stable=live&(np.linalg.norm(flow-v,axis=1)<2.5)
        if stable.sum()<3:
            return None
        v=flow[stable].mean(0)
        result=self.xy+v
        return result if inside(result,2) else None
    def process(self,im):
        if self.dead:
            return False,self.xy.copy()
        if self.first is None:
            self.anchor=self.first=cv2.getRectSubPix(im,(19,19),tuple(self.xy));self.last=im.copy();self.at=0;self.clock=1
            return True,self.xy.copy()
        q=self.optical(im) if self.variant!="template" and self.clock-self.at<=2 else None
        if q is None and self.variant in ("recover","recover_group","template"):
            q=self.search(im)
        if q is None and self.variant in ("single","group"):
            self.dead=True
        if q is not None:
            dt=max(1,self.clock-self.at);self.velocity=(.45*self.velocity+.55*(q-self.xy)/dt).clip(-12,12)
            self.xy=q.astype("f4");self.at=self.clock;self.last=im.copy()
            self.anchor=cv2.getRectSubPix(im,(19,19),tuple(self.xy))
        self.clock+=1
        return q is not None,self.xy.copy()
