"""Equivalent complete output, reused grid, native packing and learned residual."""
import ctypes
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .operator import parent,GRID
from .raw_camera.history import History

LIB=ctypes.CDLL(str(Path(__file__).with_name('fused.so')))
P=ctypes.c_void_p
LIB.transform.argtypes=[P]*5+[ctypes.c_float,ctypes.c_bool,P,ctypes.c_float,ctypes.c_float,P,P]
LIB.transform.restype=None;LIB.finish.argtypes=[P,P,P];LIB.finish.restype=None

class SharedMapHistory(History):
    def __init__(self):
        super().__init__();self.coords=None
    def update(self,image,photons):
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,(192,108),interpolation=cv2.INTER_AREA)
        if self.previous is None:
            value=image
        else:
            motion=self.flow.calc(small,self.previous,None)
            coords=GRID+2*cv2.resize(motion,(384,216),interpolation=cv2.INTER_LINEAR)
            self.coords=coords
            aligned=cv2.remap(self.average,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            difference=cv2.blur(cv2.absdiff(gray,cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)),(3,3)).astype('f4')
            variance=36.+255.*gray.astype('f4')/photons+9.*(255./photons)**2
            confidence=.67*variance/(variance+difference*difference)
            valid=(coords[...,0]>=0)&(coords[...,0]<=383)&(coords[...,1]>=0)&(coords[...,1]<=215)
            confidence*=valid
            value=np.rint(image+(aligned.astype('f4')-image)*confidence[...,None]).clip(0,255).astype('u1')
        self.previous=small;self.average=value
        return value

class Correction(nn.Module):
    def __init__(self,src):
        super().__init__();self.entry=src.entry;self.coarse=src.coarse;self.output=src.output
    def forward(self,packed):
        h=F.leaky_relu(self.entry(packed),.1)
        return self.output(F.leaky_relu(h+self.coarse(h),.1))

class Optimized:
    def __init__(self,fold,net):
        self.base=parent(fold);self.base.history=SharedMapHistory()
        self.correction=Correction(net).eval().to(memory_format=torch.channels_last)
        self.x=np.empty((108,192,31),'f4')
        self.tensor=torch.from_numpy(self.x).permute(2,0,1)[None]
        self.previous=None;self.calls=[];self.meta={}
    @torch.inference_mode()
    def process(self,code,stamp,l,ms):
        if code.shape!=(216,384) or code.dtype!=np.uint16:
            raise ValueError('Expected unpacked uint16 calibrated RAW12, shape (216,384)')
        code=np.ascontiguousarray(code);t0=time.perf_counter_ns()
        base=self.base.process(code,stamp,l,ms);t1=time.perf_counter_ns()
        history=self.previous is not None;coords=self.base.history.coords
        if history:
            aligned=cv2.remap(self.previous,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            gray=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
            delta=cv2.blur(cv2.absdiff(gray,cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)),(3,3))
        else:
            aligned=base;gray=delta=aligned;coords=GRID
        if (l,ms) not in self.meta:
            m=torch.tensor([[l,ms]],dtype=torch.float32)
            self.meta[(l,ms)]=float(torch.log2(m[:,0]/200)/3),float((m[:,1]-12)/8)
        out=np.empty_like(base);next_=np.empty_like(base);c0,c1=self.meta[(l,ms)]
        LIB.transform(base.ctypes.data,aligned.ctypes.data,gray.ctypes.data,delta.ctypes.data,coords.ctypes.data,float(l*ms/8),history,code.ctypes.data,c0,c1,next_.ctypes.data,self.x.ctypes.data)
        self.previous=next_;t2=time.perf_counter_ns()
        correction=self.correction(self.tensor).permute(0,2,3,1).contiguous().numpy();t3=time.perf_counter_ns()
        LIB.finish(base.ctypes.data,correction.ctypes.data,out.ctypes.data)
        self.calls.append([t1-t0,t2-t1,t3-t2,time.perf_counter_ns()-t3])
        return out
