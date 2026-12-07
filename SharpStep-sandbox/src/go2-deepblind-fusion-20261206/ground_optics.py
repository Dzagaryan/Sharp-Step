"""Estimate local floor visibility and invert its distinct shutter operator inside DeepBlind."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from study_data import HERE
from geometry import A
from optical_fusion import conv
from phase_fusion import grids
from exposure_operator import ExposureOperator
from models import get_backbone

class GroundOptics(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=get_backbone("blind")
        self.sensor=nn.Sequential(nn.Conv1d(50,20,3,padding=1),nn.SiLU(),nn.Conv1d(20,12,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(120,12))
        self.command=nn.Sequential(nn.Conv1d(21,20,3,padding=1),nn.SiLU(),nn.Conv1d(20,12,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(120,12))
        self.fuse=nn.Sequential(conv(6+10+24+1,36),conv(36,32))
        self.visibility=nn.Conv2d(32,1,1)
        self.steps=nn.Conv2d(32,2,1)
        self.prox=nn.ModuleList(nn.Sequential(conv(32+9,24),nn.Conv2d(24,3,3,padding=1)) for _ in range(2))
        self.register_buffer("camera",torch.as_tensor(A,dtype=torch.float32))
        self.register_buffer("inverse_camera",torch.as_tensor(np.linalg.inv(A),dtype=torch.float32))
        for p in self.prox:
            nn.init.zeros_(p[-1].weight);nn.init.zeros_(p[-1].bias)
        self.floor_logits=None
    def forward(self,img,xy,maps,s,c,plane,disable_floor=False):
        base=self.base(img)
        b,_,h,w=img.shape
        normal=plane.float()
        with torch.autocast(device_type=img.device.type,enabled=False):
            nominal,rot=maps.float().unbind(1)
            vector=((nominal-rot)@self.camera)[:,:,:,:1]*1.5
            floor=rot+vector@(normal@self.inverse_camera)[:,None,None,:]
            local,flow=grids(nominal,xy,h,w)
            _,floor_flow=grids(floor,xy,h,w)
            rays=self.inverse_camera@torch.cat((local[None]+xy[:,:,None],img.new_ones(b,1,h*w)),1)
            inv_distance=(normal[:,:,None]*rays).sum(1).reshape(b,1,h,w).clamp(-5,5)
            op=ExposureOperator.from_grid(local[None,None]+flow.flatten(3),h,w)
            floor_op=ExposureOperator.from_grid(local[None,None]+floor_flow.flatten(3),h,w)
        sh=self.sensor(s.transpose(1,2));ch=self.command(c.transpose(1,2))
        visual=F.avg_pool2d(torch.cat((img,base,flow[:,::2].flatten(1,2)/4,inv_distance),1),2)
        aux=torch.cat((sh,ch),1)[:,:,None,None].expand(-1,-1,*visual.shape[-2:])
        blocks=self.fuse(torch.cat((visual,aux),1));embedding=F.interpolate(blocks,size=(h,w),mode="bilinear",align_corners=False)
        self.floor_logits=self.visibility(embedding).float()
        visibility=self.floor_logits.sigmoid()*(inv_distance/.12).clamp(0,1)
        if disable_floor:visibility=torch.zeros_like(visibility)
        rates=.08+.64*self.steps(embedding).float().sigmoid()
        with torch.autocast(device_type=img.device.type,enabled=False):
            norm=(op.adjoint(1-visibility)+floor_op.adjoint(visibility)).clamp_min(.15)
            estimate=base.float()
            for step,prior in enumerate(self.prox):
                forward=(1-visibility)*op.apply(estimate)+visibility*floor_op.apply(estimate)
                diff=img.float()-forward
                corrected=(op.adjoint((1-visibility)*diff)+floor_op.adjoint(visibility*diff))/norm
                features=torch.cat((embedding.float(),estimate,diff,corrected),1)
                estimate=estimate+rates[:,step:step+1]*corrected+.1*prior(features)
        return estimate
