"""Deblur with a depth-conditioned plane for each ray, spanning centimetre and room distances."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from exposure_operator import ExposureOperator
from models import get_backbone
from optical_fusion import conv
from phase_fusion import grids


def local_operator(maps, origin, depth):
    # For a depth-z frontoparallel plane H(z) = R + u e3^T / z. Inverting this
    # rank-one update analytically keeps the sampling exact even very close to a surface.
    b,_,h,w=depth.shape
    nominal,rotation=maps.float().unbind(1)
    y,x=torch.meshgrid(torch.arange(h,device=depth.device),torch.arange(w,device=depth.device),indexing="ij")
    local=torch.stack((x,y)).flatten(1).float()
    pixels=torch.cat((local[None]+origin[:,:,None],depth.new_ones(b,1,h*w)),1)
    invrot=torch.linalg.inv(rotation)
    axis=1.5*(invrot@(nominal-rotation))[:,:,:,-1:]
    q=invrot@pixels[:,None]
    normalized=q[:,:,:2]/q[:,:,2:].clamp_min(.001)
    inverse_depth=depth.flatten(2).reciprocal()[:,None]
    scale=1+axis[:,:,2:]*inverse_depth
    grid=normalized*scale-axis[:,:,:2]*inverse_depth-origin[:,None,:,None]
    valid=(q[:,:,2:]>0)&(scale>0)&(grid[:,:,0:1]>=-1.e-4)&(grid[:,:,0:1]<=w-1+1.e-4)&(grid[:,:,1:2]>=-1.e-4)&(grid[:,:,1:2]<=h-1+1.e-4)
    op=ExposureOperator.from_grid(grid,h,w)
    weights=depth.new_ones(1,op.n,1,1);weights[:,[0,-1]]=.5;weights/=weights.sum()
    mass=(valid*weights).sum(1).reshape(b,1,h,w)
    # Normalize the surviving slices. Coverage gates the data term when the view changes.
    multiplier=(valid/mass.flatten(2).clamp_min(1.e-6)[:,None]).transpose(1,2).reshape(b,1,-1)
    op.taps=[(indices,tap*multiplier) for indices,tap in op.taps]
    return op,mass


class DepthRangeFusion(nn.Module):
    def __init__(self,regime):
        super().__init__()
        if regime not in ("wide","limited"):raise ValueError(regime)
        self.regime=regime
        self.base=get_backbone("blind")
        self.sensors=nn.Sequential(nn.Conv1d(50,20,3,padding=1),nn.SiLU(),nn.Conv1d(20,12,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(120,12))
        self.commands=nn.Sequential(nn.Conv1d(21,20,3,padding=1),nn.SiLU(),nn.Conv1d(20,12,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(120,12))
        self.local=nn.Sequential(conv(26,32),conv(32,32))
        self.fusion=nn.Sequential(conv(56,40),conv(40,32))
        self.depth_head=nn.Conv2d(32,1,1);self.step=nn.Conv2d(32,2,1)
        self.regularizers=nn.ModuleList(nn.Sequential(conv(42,24),nn.Conv2d(24,3,3,padding=1)) for _ in range(2))
        nn.init.zeros_(self.depth_head.weight);nn.init.constant_(self.depth_head.bias,float(np.log(1.5)))
        for layer in self.regularizers:
            nn.init.zeros_(layer[-1].weight);nn.init.zeros_(layer[-1].bias)
        self.supervision={}

    def forward(self,img,origin,maps,s,c,diagnostic_depth=None):
        base=self.base(img);b,_,h,w=img.shape
        _,finite=grids(maps[:,0],origin,h,w);_,rot=grids(maps[:,1],origin,h,w)
        motion=torch.cat((finite[:,::2].flatten(1,2),rot[:,::2].flatten(1,2)),1)/5
        visual=self.local(F.avg_pool2d(torch.cat((img,base,motion),1),2))
        temporal=torch.cat((self.sensors(s.transpose(1,2)),self.commands(c.transpose(1,2))),1)
        hidden=self.fusion(torch.cat((visual,temporal[:,:,None,None].expand(-1,-1,*visual.shape[-2:])),1))
        log_depth=self.depth_head(hidden).float()
        self.supervision={"log_depth":log_depth}
        embedding=F.interpolate(hidden.float(),size=(h,w),mode="bilinear",align_corners=False)
        with torch.autocast(device_type=img.device.type,enabled=False):
            depth=F.interpolate(log_depth,size=(h,w),mode="bilinear",align_corners=False).clamp(np.log(.002),np.log(30)).exp()
            if diagnostic_depth is not None:depth=diagnostic_depth
            if self.regime=="limited":depth=depth.clamp(.25,12.5)
            op,mass=local_operator(maps.float(),origin.float(),depth.float())
            norm=op.adjoint(mass).clamp_min(.2)
            steps=.08+.6*self.step(embedding).float().sigmoid()
            estimate=base.float()
            for k,reg in enumerate(self.regularizers):
                residual=mass*(img.float()-op.apply(estimate))
                correction=op.adjoint(residual)/norm
                features=torch.cat((embedding,estimate,residual,correction,mass),1)
                estimate=estimate+steps[:,k:k+1]*correction+.1*reg(features)
        return estimate
