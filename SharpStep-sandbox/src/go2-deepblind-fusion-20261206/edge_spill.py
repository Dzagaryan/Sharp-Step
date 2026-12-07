"""Estimate the contribution of the unobserved scene to pixels inside the shutter image."""
import torch
from torch import nn
import torch.nn.functional as F

from exposure_operator import ExposureOperator
from optical_fusion import conv
from outer_field import OuterField
from phase_fusion import grids

REGIMES=("spill_image","spill_supervised")
MARGIN=12


class SpillRestorer(OuterField):
    def __init__(self,regime):
        if regime not in REGIMES:
            raise ValueError(regime)
        super().__init__("fixed_edge")
        self.recipe=regime
        def encoder(channels):
            return nn.Sequential(nn.Conv1d(channels,12,3,padding=1),nn.SiLU(),
                                 nn.Flatten(),nn.Linear(120,8))
        self.spill_sensors=encoder(50)
        self.spill_commands=encoder(21)
        self.field=nn.Sequential(conv(3+8+8+8,24),conv(24,16),nn.Conv2d(16,5,1))
        self.exterior=nn.Sequential(conv(3+3+2+5+8+8,24),conv(24,24),nn.Conv2d(24,3,3,padding=1))
        self.exterior_prediction=None

    def forward(self,img,origin,maps,s,c,disable_spill=False):
        b,_,h,w=img.shape
        margin=MARGIN
        local,finite=grids(maps[:,0],origin,h,w)
        _,rotation=grids(maps[:,1],origin,h,w)
        endpoints=torch.cat((finite[:,0],finite[:,-1],rotation[:,0],rotation[:,-1]),1)
        signals=torch.cat((self.spill_sensors(s.transpose(1,2)),self.spill_commands(c.transpose(1,2))),1)
        low=F.avg_pool2d(torch.cat((img,endpoints/8),1),4)
        control=self.field(torch.cat((low,signals[:,:,None,None].expand(-1,-1,*low.shape[-2:])),1))
        control=F.interpolate(control.float(),size=(h,w),mode="bilinear",align_corners=False)
        with torch.autocast(device_type=img.device.type,enabled=False):
            factor=.125+2.625*control[:,:1].sigmoid()
            node=torch.linspace(-1,1,finite.shape[1],device=img.device)[None,:,None,None,None]
            delta=rotation+factor[:,None]*(finite-rotation)
            delta=delta+4*control[:,None,1:3].tanh()*node+3*control[:,None,3:5].tanh()*node.square()
            pad=(margin,)*4
            rep=F.pad(img.float(),pad,mode="replicate")
            refl=F.pad(img.float(),pad,mode="reflect")
            y,x=torch.meshgrid(torch.arange(-margin,h+margin,device=img.device),torch.arange(-margin,w+margin,device=img.device),indexing="ij")
            coordinates=torch.stack((x-x.clamp(0,w-1),y-y.clamp(0,h-1))).float()[None]/margin
            outside=(coordinates!=0).any(1,keepdim=True)
            hints=torch.cat((rep,refl,coordinates.expand(b,-1,-1,-1),F.pad(control,pad,mode="replicate"),
                             signals.float()[:,:,None,None].expand(-1,-1,h+2*margin,w+2*margin)),1)
            exterior=refl+.35*self.exterior(hints).tanh()
            self.exterior_prediction=exterior if self.training else None
            if disable_spill:
                observation=img
            else:
                op=ExposureOperator.from_grid(local[None,None]+delta.flatten(3)+margin,h,w,(h+2*margin,w+2*margin))
                missing=op.apply((exterior-rep)*outside)
                observation=(img.float()-missing).clamp(0,1)
        return super().forward(observation,origin,maps,s,c)
