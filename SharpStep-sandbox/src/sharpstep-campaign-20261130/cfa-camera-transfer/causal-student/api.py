"""One RAW per call, true four-site geometry, one registered causal state."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
BASE=PARENT.parent
Y,X=np.indices((108,192),dtype='f4')
GRID=np.dstack((X,Y))

def phases(code):
    a=(code.astype('f4')-128)/3840
    return np.ascontiguousarray(a.reshape(108,2,192,2).transpose(0,2,1,3).reshape(108,192,4))

class History:
    def __init__(self):
        self.stamp=None;self.previous=None;self.average=None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.flow.setFinestScale(1)

    def update(self,code,stamp,light,ms):
        if code.shape!=(216,384) or code.dtype!=np.uint16 or code.max()>4095: raise ValueError('Expected unpacked 12-bit RGGB')
        if not np.isfinite(stamp) or self.stamp is not None and stamp<=self.stamp:raise ValueError('Non-increasing capture time')
        current=phases(code);green=(current[:,:,1]+current[:,:,2])*.5
        gray=np.rint(np.clip(255*green,0,255)).astype('u1')
        if self.previous is None:
            past=current;fused=current;conf=np.zeros_like(green)
        else:
            coords=GRID+self.flow.calc(gray,self.previous,None)
            past=cv2.remap(self.average,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            diff=cv2.blur(np.abs(green-(past[:,:,1]+past[:,:,2])*.5),(3,3))
            dose=light*ms/8;var=.00055+np.maximum(green,0)/dose+9/dose**2
            conf=.74*var/(var+diff**2)
            conf*=((coords[:,:,0]>=0)&(coords[:,:,0]<=191)&(coords[:,:,1]>=0)&(coords[:,:,1]<=107))
            fused=current+conf[:,:,None]*(past-current)
        self.average=fused;self.previous=gray;self.stamp=stamp
        return np.concatenate((current,past,fused,conf[...,None]),-1)


def bilinear_kernel():
    w=torch.zeros(12,4,3,3)
    def set_(channel,site,vals):
        for plane,y,x in vals:w[4*channel+site,plane,1+y,1+x]=1/len(vals)
    set_(0,0,[(0,0,0)]);set_(0,1,[(0,0,0),(0,0,1)]);set_(0,2,[(0,0,0),(0,1,0)]);set_(0,3,[(0,y,x) for y in (0,1) for x in (0,1)])
    set_(1,0,[(1,0,0),(1,0,-1),(2,0,0),(2,-1,0)]);set_(1,1,[(1,0,0)]);set_(1,2,[(2,0,0)]);set_(1,3,[(1,0,0),(1,1,0),(2,0,0),(2,0,1)])
    set_(2,0,[(3,y,x) for y in (-1,0) for x in (-1,0)]);set_(2,1,[(3,-1,0),(3,0,0)]);set_(2,2,[(3,0,-1),(3,0,0)]);set_(2,3,[(3,0,0)])
    return w

class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('bilinear',bilinear_kernel())
        self.first=nn.Conv2d(15,16,3,padding=1)
        self.low=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(64,28,1),nn.LeakyReLU(.1),
            nn.Conv2d(28,28,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(28,28,3,padding=1,groups=2),nn.LeakyReLU(.1),nn.Conv2d(28,64,1),nn.PixelShuffle(2))
        self.detail=nn.Sequential(nn.Conv2d(16,16,3,padding=1,groups=2),nn.LeakyReLU(.1),nn.Conv2d(16,12,1))
        nn.init.normal_(self.detail[-1].weight,std=.001);nn.init.zeros_(self.detail[-1].bias)

    def forward(self,data,meta,spatial=False):
        if spatial:
            current=data[:,:4];inputs=torch.cat((current,current,current,torch.zeros_like(current[:,:1])),1)
        else: inputs=data
        light=torch.log2(meta[:,0:1]/200)/3;duration=(meta[:,1:2]-12)/8
        physical=torch.cat((light,duration),1)[:,:,None,None].expand(-1,-1,*data.shape[-2:])
        packed=torch.cat((2*inputs[:,:12]-1,inputs[:,12:],physical),1)
        h=F.leaky_relu(self.first(packed),.1)
        detail=self.detail(F.leaky_relu(h+self.low(h),.1))
        base=F.conv2d(F.pad(inputs[:,8:12],(1,1,1,1),'reflect'),self.bilinear)
        return F.pixel_shuffle(base+detail,2)

class Stream:
    def __init__(self,model,spatial=False):
        self.model=model;self.spatial=spatial;self.history=History()
    @torch.inference_mode()
    def process(self,code,stamp,l,ms):
        if self.spatial:
            a=phases(code);x=np.concatenate((a,a,a,np.zeros_like(a[:,:,:1])),-1)
        else:x=self.history.update(code,stamp,l,ms)
        feat=torch.from_numpy(x).permute(2,0,1)[None].contiguous(memory_format=torch.channels_last)
        out=self.model(feat,feat.new_tensor([[l,ms]]),self.spatial)[0]
        return out.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
