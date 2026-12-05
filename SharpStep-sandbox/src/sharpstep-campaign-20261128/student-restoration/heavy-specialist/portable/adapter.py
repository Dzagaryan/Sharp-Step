"""Full-frame causal motion gate and lightweight directional residual."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reference import as_rgb_tensor,as_rgb_array
CUTOFF=2.2360680103302

def strength(field):
    plane=field.astype('f4')-128
    return float(np.quantile(np.sqrt(plane[0]**2+plane[1]**2),.75))

class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(14*4,16,3,padding=1)
        self.conv1=nn.Conv2d(16,16,3,padding=1)
        self.conv2=nn.Conv2d(16,16,3,padding=2,dilation=2)
        self.conv3=nn.Conv2d(16,16,3,padding=1)
        self.head=nn.Conv2d(16,12,3,padding=1)
        self.physical_gain=nn.Parameter(torch.zeros(2,3,1,1))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Only a 2-D base grid, reused at each exposure. Set separately for every process/size.
        self.grids={}
    def differences(self,base,field):
        batch,channels,h,w=base.shape
        size=(h,w)
        if size not in self.grids:
            y,x=torch.meshgrid(torch.linspace(-1,1,h,device=base.device),
                               torch.linspace(-1,1,w,device=base.device),indexing='ij')
            self.grids[size]=torch.stack([x,y],dim=-1)[None]
        loc=self.grids[size]
        disp=field.permute(0,2,3,1)*field.new_tensor((2/(w-1),2/(h-1)))
        grid=torch.cat([loc+dist*disp for dist in (-.35,.35,-.75,.75)],dim=2)
        shifted=F.grid_sample(base,grid,mode='bilinear',padding_mode='border',align_corners=True)
        lo,hi,mid,far=shifted.split(w,dim=3)
        return base-(lo+hi)*.5,base-(mid+far)*.5
    def forward(self,base,raw,field):
        small,large=self.differences(base,field)
        features=torch.cat((base-.5,raw-base,small,large,(field/8).clamp(-4.,4.)),dim=1)
        x=F.leaky_relu(self.entry(F.pixel_unshuffle(features,2)),.1)
        y=F.leaky_relu(self.conv1(x),.1)
        y=F.leaky_relu(self.conv2(y),.1)
        x=x+self.conv3(y)
        correction=F.pixel_shuffle(self.head(F.leaky_relu(x,.1)),2)
        return base + self.physical_gain[0]*small + self.physical_gain[1]*large + correction

@torch.inference_mode()
def enhance(net,image,prior,field,gate=True):
    if gate and strength(field)<CUTOFF:
        return prior
    raw=as_rgb_tensor(image);base=as_rgb_tensor(prior)
    motion=torch.from_numpy(np.ascontiguousarray(field[None])).float()-128
    return as_rgb_array(net(base,raw,motion))

