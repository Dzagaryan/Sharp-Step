"""Reconstruct latent radiance outside the sensor field jointly with the reported image."""
import torch
from torch import nn
import torch.nn.functional as F

from exposure_operator import ExposureOperator
from optical_fusion import conv, get_backbone
from phase_fusion import grids

REGIMES=("fixed_edge","free_edge")


def center(x,margin):
    return x[...,margin:-margin,margin:-margin]


def extend(x,margin,mode):
    return F.pad(x,(margin,margin,margin,margin),mode=mode)


def replication_adjoint(x,margin):
    """Transpose of replicating a rectangular source into a wider latent domain."""
    h,w=x.shape[-2]-2*margin,x.shape[-1]-2*margin
    inner=x[...,margin:-margin]
    horizontal=inner+F.pad(x[...,:margin].sum(-1,keepdim=True),(0,w-1))+F.pad(x[...,-margin:].sum(-1,keepdim=True),(w-1,0))
    return (horizontal[...,margin:-margin,:]+F.pad(horizontal[...,:margin,:].sum(-2,keepdim=True),(0,0,0,h-1))+
            F.pad(horizontal[...,-margin:,:].sum(-2,keepdim=True),(0,0,h-1,0)))


class OuterField(nn.Module):
    def __init__(self,regime):
        super().__init__()
        if regime not in REGIMES:raise ValueError(regime)
        self.regime=regime
        self.base=get_backbone("blind")
        def temporal(channels):
            return nn.Sequential(nn.Conv1d(channels,20,3,padding=1),nn.SiLU(),nn.Conv1d(20,12,3,padding=1),
                                 nn.SiLU(),nn.Flatten(),nn.Linear(120,12))
        self.sensors=temporal(50);self.commands=temporal(21)
        self.visual=nn.Sequential(conv(26,32),conv(32,32))
        self.fuse=nn.Sequential(conv(56,32),conv(32,24))
        self.depth=nn.Conv2d(24,1,1);self.rates=nn.Conv2d(24,2,1)
        self.priors=nn.ModuleList(nn.Sequential(conv(24+3+3+3+1,24),nn.Conv2d(24,3,3,padding=1)) for _ in range(2))
        nn.init.zeros_(self.depth.weight);nn.init.constant_(self.depth.bias,-.693147)
        for block in self.priors:
            nn.init.zeros_(block[-1].weight);nn.init.zeros_(block[-1].bias)
        self.supervision={}

    def forward(self,img,origin,maps,s,c,mode=None,margin=12):
        mode=mode or self.regime
        if mode not in (*REGIMES,"static_reflect"):raise ValueError(mode)
        b,_,h,w=img.shape
        base=self.base(img)
        local,finite=grids(maps[:,0],origin,h,w)
        _,rotation=grids(maps[:,1],origin,h,w)
        visual=torch.cat((img,base,finite[:,::2].flatten(1,2)/4,rotation[:,::2].flatten(1,2)/4),1)
        visual=self.visual(F.avg_pool2d(visual,2))
        signal=torch.cat((self.sensors(s.transpose(1,2)),self.commands(c.transpose(1,2))),1)
        emb=self.fuse(torch.cat((visual,signal[:,:,None,None].expand(-1,-1,*visual.shape[-2:])),1))
        emb=F.interpolate(emb.float(),size=(h,w),mode="bilinear",align_corners=False)
        factor=.125+2.625*self.depth(emb).float().sigmoid()
        rates=.08+.64*self.rates(emb).float().sigmoid()
        with torch.autocast(device_type=img.device.type,enabled=False):
            delta=rotation+factor[:,None]*(finite-rotation)
            grid=local[None,None]+delta.flatten(3)+margin
            op=ExposureOperator.from_grid(grid,h,w,(h+2*margin,w+2*margin))
            self.outside_fraction=((grid[:,:,0]<0)|(grid[:,:,0]>w+2*margin-1)|
                                   (grid[:,:,1]<0)|(grid[:,:,1]>h+2*margin-1)).float().mean((1,2)).detach()
            base=base.float()
            mask=F.pad(torch.ones_like(img[:,:1]),(margin,margin,margin,margin))
            outside=1-mask
            padded=mode!="fixed_edge"
            padding="replicate" if mode=="fixed_edge" else "reflect"
            fixed_start=extend(base,margin,padding)
            latent=fixed_start
            norm=op.adjoint(torch.ones_like(img[:,:1]))
            if mode=="fixed_edge":norm=replication_adjoint(norm,margin)
            norm=norm.clamp_min(.15)
            features=extend(emb,margin,"replicate") if padded else emb
            steps=extend(rates,margin,"replicate") if padded else rates
            for n,prior in enumerate(self.priors):
                residual=img.float()-op.apply(latent)
                adjoint=op.adjoint(residual)
                if mode=="fixed_edge":adjoint=replication_adjoint(adjoint,margin)
                direction=adjoint/norm
                state=latent if padded else center(latent,margin)
                discrepancy=F.pad(residual,(margin,margin,margin,margin)) if padded else residual
                band=outside if padded else torch.zeros_like(img[:,:1])
                local_update=.1*prior(torch.cat((features,state,discrepancy,direction,band),1))
                state=state+steps[:,n:n+1]*direction+local_update
                if mode=="static_reflect":latent=mask*state+outside*fixed_start
                elif padded:latent=state
                else:latent=extend(state,margin,"replicate")
            return center(latent,margin)
