"""Frozen camera parent and a zero-output multiscale correction, with optional reused DIS."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
BASE=PARENT.parent
PREVIOUS=PARENT/'causal-student'
sys.path.insert(0,str(PARENT))
from raw_camera.runtime import RawCamera
from raw_camera.history import GRID

def export_other():
    sys.path.insert(0,str(BASE/'fast-restoration'))
    from processor import Fixed,FastRestore
    path=HERE/'parents/holdout.pt'
    if path.is_file():return path
    path.parent.mkdir(parents=True,exist_ok=True)
    net=FastRestore().eval();net.load_state_dict(torch.load(PARENT/'weights/holdout/y.pt',map_location='cpu',weights_only=True))
    fixed=Fixed(net,'video').eval().to(memory_format=torch.channels_last)
    x=torch.zeros(1,9,216,384).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():torch.jit.trace(fixed,(x,x[:,6:9],torch.zeros(1,2))).save(str(path.with_suffix('.tmp')))
    path.with_suffix('.tmp').replace(path);return path

def parent(fold):
    op=RawCamera()
    if fold=='holdout':op.model=torch.jit.load(str(HERE/'parents/holdout.pt'),map_location='cpu').eval()
    return op

class ObserveFlow:
    def __init__(self,source):self.source=source;self.motion=None
    def calc(self,*args):
        self.motion=self.source.calc(*args)
        return self.motion

def pack(rgb):
    return rgb.reshape(108,2,192,2,3).transpose(0,2,4,1,3).reshape(108,192,12)

class Features:
    def __init__(self,fold,additional=True):
        self.op=parent(fold);self.additional=additional;self.previous=None
        if additional:
            self.flow=ObserveFlow(self.op.history.flow);self.op.history.flow=self.flow
    def frame(self,raw,stamp,l,ms):
        base=self.op.process(raw,stamp,l,ms)
        if self.additional and self.previous is not None:
            coords=GRID+2*cv2.resize(self.flow.motion,(384,216),interpolation=cv2.INTER_LINEAR)
            aligned=cv2.remap(self.previous,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            gray=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
            delta=cv2.blur(cv2.absdiff(gray,cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)),(3,3)).astype('f4')
            dose=l*ms/8;var=20+140*gray.astype('f4')/dose+5*(255/dose)**2
            conf=.72*var/(var+delta**2)
            conf*=((coords[:,:,0]>=0)&(coords[:,:,0]<=383)&(coords[:,:,1]>=0)&(coords[:,:,1]<=215))
            other=np.rint(base+conf[...,None]*(aligned.astype('f4')-base)).clip(0,255).astype('u1')
            half=cv2.resize(conf,(192,108),interpolation=cv2.INTER_AREA)
        else:
            other=base;half=np.zeros((108,192),'f4')
        self.previous=other if self.additional else None
        sites=(raw.astype('f4')-128)/3840
        sites=sites.reshape(108,2,192,2).transpose(0,2,1,3).reshape(108,192,4)
        features=np.concatenate((pack(base).astype('f4')/255,pack(other).astype('f4')/255,sites,half[...,None]),axis=2)
        return base,features

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(31,16,1)
        self.coarse=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(64,32,1),nn.LeakyReLU(.1),
            nn.Conv2d(32,32,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(32,32,3,padding=1,groups=2),
            nn.LeakyReLU(.1),nn.Conv2d(32,64,1),nn.PixelShuffle(2))
        self.output=nn.Sequential(nn.Conv2d(16,16,3,padding=1,groups=2),nn.LeakyReLU(.1),nn.Conv2d(16,12,1))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
    def forward(self,x,meta,spatial=False):
        base=x[:,:12];innovation=4*(x[:,24:28]-x[:,[0,5,6,11]])
        past=4*(x[:,12:24]-base);conf=x[:,28:29]
        if spatial:past=torch.zeros_like(past);conf=torch.zeros_like(conf)
        conditions=torch.stack((torch.log2(meta[:,0]/200)/3,(meta[:,1]-12)/8),1)[:,:,None,None].expand(-1,-1,*base.shape[2:])
        packed=torch.cat((2*base-1,innovation,past,conf,conditions),1)
        h=F.leaky_relu(self.entry(packed),.1)
        delta=self.output(F.leaky_relu(h+self.coarse(h),.1))
        return F.pixel_shuffle(base+.20*delta,2)

class Stream:
    def __init__(self,fold,model=None,spatial=False):
        self.model=model;self.spatial=spatial;self.base=parent(fold) if model is None else None
        self.front=None if model is None else Features(fold,not spatial)
    @torch.inference_mode()
    def process(self,code,stamp,l,ms):
        if self.model is None:return self.base.process(code,stamp,l,ms)
        base,x=self.front.frame(code,stamp,l,ms)
        data=torch.from_numpy(x).permute(2,0,1)[None].contiguous(memory_format=torch.channels_last)
        out=self.model(data,data.new_tensor([[l,ms]]),self.spatial)[0]
        return out.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
