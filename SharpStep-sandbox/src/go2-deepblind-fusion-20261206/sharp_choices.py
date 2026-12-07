"""Generate several local sharp images from RGB and select them using direct robot inputs."""
import torch
from torch import nn
import torch.nn.functional as F

CANDIDATES=5
TILE=8


def block(channels,out,dilation=1):
    return nn.Sequential(nn.Conv2d(channels,out,3,padding=dilation,dilation=dilation),nn.SiLU())


class CandidateBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(block(24,40),block(40,40))
        self.context=nn.Sequential(block(40,40,2),block(40,40,4),block(40,40))
        self.heads=nn.Conv2d(40,(CANDIDATES-1)*3*4,3,padding=1)

    def forward(self,image,anchor):
        encoded=self.stem(F.pixel_unshuffle(torch.cat((image,anchor),1),2))
        residual=F.pixel_shuffle(self.heads(encoded+self.context(encoded)),2)
        b,_,h,w=residual.shape
        outputs=(anchor[:,None]+.18*residual.reshape(b,CANDIDATES-1,3,h,w).tanh()).clamp(0,1)
        return torch.cat((anchor[:,None],outputs),1)


def tile_errors(candidates,sharp):
    b,k,c,h,w=candidates.shape
    errors=(candidates.float()-sharp[:,None]).square().mean(2)
    return F.avg_pool2d(errors.reshape(b,k,h,w),TILE,TILE)


def bank_loss(candidates,sharp):
    errors=tile_errors(candidates[:,1:],sharp)
    best=errors.min(1).values
    others=errors.sum(1)-best
    return (.95*best + .05*others/(CANDIDATES-2)).mean()


def projected(maps,origin,h,w):
    yy,xx=torch.meshgrid(torch.arange(h//TILE,device=origin.device)*TILE+(TILE-1)/2,
                         torch.arange(w//TILE,device=origin.device)*TILE+(TILE-1)/2,indexing="ij")
    uv=torch.stack((xx.flatten(),yy.flatten()),0)[None]+origin.float()[:,:,None]
    points=torch.cat((uv,torch.ones_like(uv[:,:1])),1)
    ray=maps.float()@points[:,None,None]
    delta=ray[:,:,:,:2]/ray[:,:,:,2:3].clamp_min(.01)-uv[:,None,None]
    return (delta/8).clamp(-8,8).reshape(len(maps),36,h//TILE,w//TILE)


class ChoiceRouter(nn.Module):
    def __init__(self):
        super().__init__()
        def history(c):
            return nn.Sequential(nn.Conv1d(c,16,3,padding=1),nn.SiLU(),
                                 nn.Conv1d(16,12,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(120,16))
        self.sensor=history(50);self.command=history(21)
        self.image=block(48,32)
        self.geometry=block(36,24)
        self.mix=nn.Sequential(block(32+24+32,48),block(48,32),nn.Conv2d(32,CANDIDATES,1))

    def forward(self,image,anchor,candidates,origin,maps,s,c):
        pooled=lambda x:F.avg_pool2d(x,TILE,TILE)
        pair=torch.cat((image,anchor),1)
        feat=torch.cat((pair,(candidates[:,1:]-anchor[:,None]).flatten(1,2)*8),1)
        mean=pooled(feat)
        std=(pooled(feat.square())-mean.square()).clamp_min(1.e-8).sqrt()
        dx=F.pad((pair[:,:,:,1:]-pair[:,:,:,:-1]).abs(),(0,1,0,0))
        dy=F.pad((pair[:,:,1:]-pair[:,:,:-1]).abs(),(0,0,0,1))
        visual=self.image(torch.cat((mean,std,pooled(dx)*4,pooled(dy)*4),1))
        motion=self.geometry(projected(maps,origin,*image.shape[-2:]))
        signals=torch.cat((self.sensor(s.transpose(1,2)),self.command(c.transpose(1,2))),1)
        return self.mix(torch.cat((visual,motion,signals[:,:,None,None].expand(-1,-1,*visual.shape[-2:])),1)).softmax(1)


def render(candidates,weights,hard=False):
    if hard:
        weights=F.one_hot(weights.argmax(1),num_classes=candidates.shape[1]).permute(0,3,1,2).float()
    weights=F.interpolate(weights,size=candidates.shape[-2:],mode="nearest")
    return (candidates*weights[:,:,None]).sum(1)
