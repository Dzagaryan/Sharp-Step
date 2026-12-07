"""Common DeepBlind residual inputs, with ordered raw packets, original camera coordinates and a frozen RGB image."""
from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
from sharp_choices import projected

WIDTH = 24
SCALE = 4


class Features(NamedTuple):
    image: torch.Tensor
    anchor: torch.Tensor
    visual: torch.Tensor
    path: torch.Tensor
    sensors: torch.Tensor
    commands: torch.Tensor
    sensor_tokens: torch.Tensor
    command_tokens: torch.Tensor
    rays: torch.Tensor
    available: torch.Tensor
    raw_sensors: torch.Tensor
    raw_commands: torch.Tensor

    def mixed(self):
        return self.visual + self.path + self.sensors + self.commands


def conv(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2), nn.SiLU())


def lift(x, reference):
    return F.interpolate(x,size=reference.shape[-2:],mode='bilinear',align_corners=False)


def residual_head(w=WIDTH):
    return nn.Sequential(conv(w,w),nn.Conv2d(w,3*SCALE*SCALE,3,padding=1),nn.PixelShuffle(SCALE))


def patch(x,size):
    b,c,h,w=x.shape
    r=size//2
    return F.unfold(F.pad(x,(r,r,r,r),mode='replicate'),size).view(b,c,size*size,h,w)


def warp(x, offset):
    """Sample x at its pixel coordinates plus displacement, in feature-map pixels."""
    b,_,h,w=x.shape
    y,z=torch.meshgrid(torch.arange(h,device=x.device,dtype=x.dtype),torch.arange(w,device=x.device,dtype=x.dtype),indexing='ij')
    pos=torch.stack((z,y))[None]+offset
    grid=(pos+.5)*x.new_tensor((2/w,2/h))[None,:,None,None]-1
    return F.grid_sample(x,grid.permute(0,2,3,1),mode='bilinear',padding_mode='border',align_corners=False)


class History(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.encode=nn.Sequential(nn.Conv1d(channels,WIDTH,3,padding=1),nn.SiLU(),nn.Conv1d(WIDTH,WIDTH,3,padding=1))
        self.time=nn.Parameter(torch.randn(1,10,WIDTH)*.025)
        self.pool=nn.Linear(WIDTH,1)

    def forward(self,x,present):
        tokens=(self.encode(x.transpose(1,2)).transpose(1,2)+self.time)*present[:,None,None]
        weights=self.pool(tokens).softmax(1)
        return tokens,(tokens*weights).sum(1)[:,:,None,None]


class Inputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=nn.Sequential(conv(6*SCALE*SCALE,WIDTH),conv(WIDTH,WIDTH))
        self.geometry=nn.Sequential(conv(36,WIDTH),nn.Conv2d(WIDTH,WIDTH,1))
        self.sensor=History(50)
        self.command=History(21)

    def forward(self,packet,anchor,symmetric=False):
        x,origin,maps,s,c=packet
        visual=self.visual(F.pixel_unshuffle(torch.cat((x,anchor),1),SCALE))
        h,w=x.shape[-2:]
        # projected returns displacements normalized to 8-pixel units, in the coordinates of the whole frame.
        rays=lift(projected(maps,origin,h,w),visual).reshape(len(x),2,9,2,*visual.shape[-2:])
        present=torch.stack((rays.abs().flatten(1).amax(1)>1.e-6,s.abs().flatten(1).amax(1)>0,c.abs().flatten(1).amax(1)>0),1).to(x.dtype)
        if symmetric:
            start=rays[:,:,:4]
            end=rays[:,:,5:].flip(2)
            rays=torch.cat(((start+end)*.5,rays[:,:,4:5],(start-end).abs()),2)
        geom=self.geometry(rays.flatten(1,3))*present[:,0,None,None,None]
        st,sv=self.sensor(s,present[:,1])
        ct,cv=self.command(c,present[:,2])
        return Features(x,anchor,visual,geom,sv,cv,st,ct,rays,present,s,c)
