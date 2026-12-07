"""Fit sharp two-colour edges through a local exposure model, then combine them with a DeepBlind restoration."""
import torch
from torch import nn
import torch.nn.functional as F

from adapter_features import Inputs, WIDTH, SCALE, conv
from sharp_choices import projected, TILE

PROFILES = 3
FIELDS = 19
RECIPES = ('edge_central', 'edge_observed')


def tile_image(x):
    b,c,h,w=x.shape
    return x.reshape(b,c,h//TILE,TILE,w//TILE,TILE).permute(0,2,4,3,5,1).reshape(-1,TILE,TILE,c)


def coordinates(prototype):
    grid=torch.arange(TILE,device=prototype.device,dtype=prototype.dtype)-(TILE-1)/2
    y,x=torch.meshgrid(grid,grid,indexing='ij')
    return torch.stack((x,y),dim=-1).reshape(-1,2)


def normal(pixels):
    # The channel with the largest mean gradient also detects isoluminant colour edges.
    gx=pixels[:,:,1:]-pixels[:,:,:-1]
    gy=pixels[:,1:]-pixels[:,:-1]
    slope=torch.stack((gx.mean((1,2)),gy.mean((1,2))),dim=-1)
    channel=slope.square().sum(-1).argmax(1)
    v=slope[torch.arange(len(pixels),device=pixels.device),channel]
    length=v.norm(dim=1,keepdim=True)
    horizontal=torch.cat((torch.ones_like(length),torch.zeros_like(length)),dim=1)
    return torch.where(length>1.e-7,v/length.clamp_min(1.e-7),horizontal)


def blurred_step(position, shift):
    # Homographies give forward image displacement. A moving edge translates by +shift.
    occupancy=(.5+(position.unsqueeze(-1)-shift)/.75).clamp(0,1)
    return (occupancy.sum(-1)-.5*(occupancy[...,0]+occupancy[...,-1]))/8


def fit_tiles(pixels, n, shifts):
    colours=pixels.flatten(1,2)
    positions=n @ coordinates(n).T
    trials=torch.linspace(-4.5,4.5,19,device=n.device)
    position=positions[:,None,:]-trials[None,:,None]
    avg_colour=colours.mean(1)
    solutions=[]
    for shift in shifts.unbind(1):
        alpha=blurred_step(position,shift[:,None,None,:])
        mean=alpha.mean(-1)
        centered=alpha-mean[:,:,None]
        var=centered.square().sum(-1)
        cov=(centered[:,:,:,None]*(colours-avg_colour[:,None])[:,None]).sum(2)
        contrast=cov/(var[:,:,None]+.02)
        dark=(avg_colour[:,None]-mean[:,:,None]*contrast).clamp(0,1)
        bright=(avg_colour[:,None]+(1-mean)[:,:,None]*contrast).clamp(0,1)
        fitted=dark[:,:,None]+alpha[:,:,:,None]*(bright-dark)[:,:,None]
        error=(fitted-colours[:,None]).square().mean((2,3))
        best=error.argmin(1)
        idx=torch.arange(len(n),device=n.device)
        solution=torch.cat((n,trials[best,None],dark[idx,best],bright[idx,best],shift,error[idx,best,None].sqrt()),dim=1)
        solutions.append(solution)
    return torch.stack(solutions,dim=1)


@torch.no_grad()
def extract(packet):
    image,origin,maps,_,_=packet
    b,_,h,w=image.shape
    if h%TILE or w%TILE:
        raise ValueError('Edge-profile images must cover whole tiles')
    tiles=tile_image(image)
    n=normal(tiles)
    rays=projected(maps,origin,h,w).reshape(b,2,9,2,h//TILE,w//TILE)
    rays=rays.permute(0,4,5,1,2,3).reshape(-1,2,9,2)*8
    finite,rot=(rays*n[:,None,None,:]).sum(-1).unbind(1)
    physical=torch.stack((rot,finite,rot+2*(finite-rot)),dim=1)
    present=(maps-torch.eye(3,device=maps.device)).abs().flatten(1).amax(1)>1.e-7
    present=present.repeat_interleave((h//TILE)*(w//TILE))
    # Three plausible normal smear widths remain available in the RGB-only model.
    uniform=torch.linspace(-1,1,9,device=maps.device)[None,:]*image.new_tensor([.5,2.,5.])[:,None]
    shift=torch.where(present[:,None,None],physical,uniform[None])
    result=[]
    for start in range(0,len(n),256):
        sl=slice(start,start+256)
        result.append(fit_tiles(tiles[sl],n[sl],shift[sl]))
    return torch.cat(result).reshape(b,h//TILE,w//TILE,PROFILES,FIELDS).half()


def reconstruct(parameters,recipe):
    b,gh,gw,_,_=parameters.shape
    pars=parameters.float().reshape(-1,PROFILES,FIELDS)
    pos=(pars[:,:,:2,None]*coordinates(pars).T[None,None]).sum(2)-pars[:,:,2:3]
    if recipe=='edge_central':
        alpha=(.5+pos/.75).clamp(0,1)
    elif recipe=='edge_observed':
        alpha=blurred_step(pos,pars[:,:,None,9:18])
    else:
        raise ValueError(recipe)
    image=pars[:,:,None,3:6]+alpha[:,:,:,None]*(pars[:,:,None,6:9]-pars[:,:,None,3:6])
    images=image.reshape(b,gh,gw,PROFILES,TILE,TILE,3).permute(0,3,6,1,4,2,5).reshape(b,PROFILES,3,gh*TILE,gw*TILE)
    return images


class EdgeProfile(nn.Module):
    def __init__(self,recipe):
        super().__init__()
        self.recipe=recipe
        self.features=Inputs()
        self.candidates=conv(PROFILES*3*SCALE*SCALE,WIDTH)
        self.fit_features=conv(PROFILES*FIELDS,WIDTH,1)
        self.head=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,PROFILES*SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def decode(self,packet,anchor,parameters):
        images=reconstruct(parameters,self.recipe)
        error=images-anchor[:,None]
        fit=parameters.float().flatten(3).permute(0,3,1,2)
        visual=self.features(packet,anchor).mixed()+self.candidates(F.pixel_unshuffle(error.flatten(1,2),SCALE))
        signal=self.fit_features(fit).repeat_interleave(TILE//SCALE,2).repeat_interleave(TILE//SCALE,3)
        weights=self.head(visual+signal).tanh()/PROFILES
        return (anchor+(weights[:,:,None]*error).sum(1)).clamp(0,1)

    def forward(self,packet,anchor):
        return self.decode(packet,anchor,extract(packet))
