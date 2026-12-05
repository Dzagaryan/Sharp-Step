"""A rigid Bayer camera viewing a moving printed plane and a static textured plane."""
from pathlib import Path
import numpy as np
import cv2
import struct
import sys
import time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'mosaic-fusion/tiny-isp'))
from tiny import Tiny

def sensor(avg, seed, fid):
    v=np.empty(avg.shape[:2],dtype='f4')
    for y,x,c in ((0,0,0),(0,1,1),(1,0,1),(1,1,2)):
        v[y::2,x::2]=avg[y::2,x::2,c]
    rng=np.random.default_rng(np.random.SeedSequence([seed,fid,50,20,7814]))
    charge=rng.poisson(np.maximum(v,0)*125)+rng.normal(0,3,size=v.shape)
    q=np.rint(128+3840*charge/125).clip(0,4095).astype('u2').reshape(-1,2)
    b=np.empty((len(q),3),'u1')
    b[:,0]=q[:,0]>>4;b[:,1]=q[:,1]>>4;b[:,2]=(q[:,0]&15)|((q[:,1]&15)<<4)
    return b.tobytes()

def decode(payload,op,template,localize):
    start=time.perf_counter_ns()
    rgb=op.process(payload)
    rgb_done=time.perf_counter_ns()
    small=cv2.resize(rgb,(192,108),interpolation=cv2.INTER_AREA).astype('f4')/255
    ok,xy,s1,s2,_=localize(small,template)
    return rgb,ok,xy,s1,s2,(rgb_done-start)*1e-6,(time.perf_counter_ns()-start)*1e-6

class Stage:
    def __init__(self,src,p,r,config):
        self.base=src.Stage(p,r,config['scene_seed']);self.case=config;self.p=p;self.r=r
        self.project=np.array([[191.5,-276,0],[107.5,0,-276],[1,0,0]])
        self.fg=self.base.params[1].copy()
        d=config['depth']
        self.fg[:,:2]*=d;self.fg[:,2]=p+d*(self.fg[:,2]-p)-d*np.tan(config['bearing'])*r[:,1]
        self.base.textures[1]=np.ascontiguousarray(.27+(self.base.textures[1]-.36)*config['contrast'],dtype='f4')
        self.template=np.ascontiguousarray(self.base.textures[1][20:36,30:46])
    def offset(self,t):
        c=self.case
        return c['target_amplitude']*(np.sin(2*np.pi*c['frequency']*t+c['phase'])-np.sin(c['phase']))
    def point(self,t):
        return self.fg@np.array([37.5,27.5,1.])+self.offset(t)*self.r[:,1]
    def truth(self,t,p,r):
        v=r.T@(self.point(t)-p)
        return np.array([95.5,53.5])-138*v[1:]/v[0],v[0]
    def draw(self,t,p,r):
        a,b=self.base.textures
        proj=self.project@r.T
        bg=self.base.params[0].copy();bg[:,2]-=p
        fg=self.fg.copy();fg[:,2]+=self.offset(t)*self.r[:,1]-p
        im=cv2.warpPerspective(a,proj@bg,(384,216),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        cv2.warpPerspective(b,proj@fg,(384,216),dst=im,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
        return im
