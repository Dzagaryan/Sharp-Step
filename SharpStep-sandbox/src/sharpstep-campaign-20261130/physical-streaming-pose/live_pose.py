"""Incremental stereo angular constraints. Only push() receives observations."""
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from schedule_live import ROOT
from modules import geo
from third_pass import ORB20,ORB7
MODES=('raw','late','light','eager')

def initial(left,right,rig,fast):
    orb=ORB7 if fast else ORB20
    a,d=orb.detectAndCompute(left,None);b,e=orb.detectAndCompute(right,None)
    empty=(np.empty((0,3)),np.empty((0,2),'f4'))
    if d is None or e is None:return [empty,empty]
    pairs=[m for m in geo.MATCH.match(d,e) if m.distance<=60]
    u=np.array([a[m.queryIdx].pt for m in pairs],'f4').reshape(-1,2)
    v=np.array([b[m.trainIdx].pt for m in pairs],'f4').reshape(-1,2)
    dp=(u[:,0]-v[:,0])*rig['sign']
    keep=(dp>=1.5)&(dp<=160)&(np.abs(u[:,1]-v[:,1])<=2.)
    u,v=u[keep],v[keep]
    if not len(u):return [empty,empty]
    direct=geo.triangulate(u,v,rig['P'])
    q,o,_=cv2.calcOpticalFlowPyrLK(left,right,u[:,None],v[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geo.LK)
    q=q[:,0];dp=(u[:,0]-q[:,0])*rig['sign']
    keep=o[:,0].astype(bool)&(np.linalg.norm(q-v,axis=1)<=3)&(np.abs(u[:,1]-q[:,1])<=1.5)&(dp>=1.5)&(dp<=160)
    return [geo.triangulate(u[keep],q[keep],rig['P']) if keep.any() else empty,direct]

def advance(a,b,groups):
    # Identical image pyramid and flow gates for all states of this representation.
    active=[(g,i,X,v) for g in groups for i,(X,v) in enumerate(g) if len(v)>=12]
    if not active:return
    uv=np.concatenate([r[3] for r in active])
    q,o,_=cv2.calcOpticalFlowPyrLK(a,b,uv[:,None],None,**geo.LK)
    back,v,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**geo.LK);q=q[:,0]
    keep=o[:,0].astype(bool)&v[:,0].astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<=1)
    keep&=np.all((q>=3)&(q<[381,213]),axis=1)
    off=0
    for g,i,X,u in active:
        end=off+len(u);mask=keep[off:end];g[i]=(X[mask],q[off:end][mask]);off=end

def accepted(group,rig):
    for x,u in group:
        pose=geo.pnp(x,u,rig['K'][0],rig['size'])['orientation']
        if pose is not None:return Rotation.from_rotvec(pose)
    return None

class Layer:
    def __init__(self,rig,use_full,use_chain):
        self.rig=rig;self.use_full=use_full;self.use_chain=use_chain
        self.full=None;self.segment=None;self.prev=None;self.product=Rotation.identity()
    def push(self,i,left,right):
        if i:
            advance(self.prev,left,[x for x in (self.full,self.segment) if x is not None])
        if i==0 and self.use_full:self.full=initial(left,right,self.rig,False)
        if self.use_chain:
            if i and i%12==0 and self.product is not None:
                step=accepted(self.segment,self.rig)
                self.product=self.product*step if step is not None else None
                self.segment=None
            if i%12==0 and i<36 and self.product is not None:
                self.segment=initial(left,right,self.rig,True)
        self.prev=left
    def whole(self):
        return accepted(self.full,self.rig)

class LivePose:
    def __init__(self,mode,rig):
        assert mode in MODES
        self.mode=mode;self.rig=rig;self.index=-1
        self.raw=Layer(rig,True,mode in ('light','eager'))
        self.histeq=cv2.createCLAHE(2.,(8,8))
        self.contrast=Layer(rig,True,True) if mode=='eager' else None
        self.buffer=[]
    def replay(self,clahe,full):
        layer=Layer(self.rig,full,not full)
        for i,(a,b) in enumerate(self.buffer):
            if clahe:
                a=self.histeq.apply(a)
                b=self.histeq.apply(b) if b is not None else None
            layer.push(i,a,b)
        return layer.whole() if full else layer.product
    def push(self,left_rgb,right_rgb):
        i=self.index+1;self.index=i
        left=cv2.cvtColor(left_rgb,cv2.COLOR_RGB2GRAY)
        right=None if right_rgb is None else cv2.cvtColor(right_rgb,cv2.COLOR_RGB2GRAY)
        self.raw.push(i,left,right)
        if self.mode=='late':self.buffer.append((left,right))
        if self.contrast:
            self.contrast.push(i,self.histeq.apply(left),None if right is None else self.histeq.apply(right))
        if i<36:return None
        assert i==36
        q=self.raw.whole()
        if q is not None or self.mode=='raw':return q,'raw' if q is not None else 'fail'
        if self.mode in ('late','eager'):
            for label,full in [('clahe-whole',True),('clahe-chain',False)]:
                if self.mode=='late':q=self.replay(True,full)
                else:q=self.contrast.whole() if full else self.contrast.product
                if q is not None:return q,label
        q=self.replay(False,False) if self.mode=='late' else self.raw.product
        return q,'raw-chain' if q is not None else 'fail'
