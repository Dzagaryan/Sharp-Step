"""Use delivered motion and telemetry to select the spatial context of the same frozen DeepBlind."""
import torch
from torch import nn
import torch.nn.functional as F

from exposure_operator import ExposureOperator
from sharp_choices import TILE, projected
from tile_probe import windows

VISUAL=12
GEOMETRY=8
RAW=100
COMMAND=42
GROUPS=(0,)*VISUAL+(1,)*GEOMETRY+((2,)*RAW+(3,)*COMMAND)*2


def pool(value):
    return F.avg_pool2d(value,TILE,TILE)


def inner(first, second):
    return pool((first*second).mean(1,keepdim=True))


def seam_features(grid, length):
    boundaries=grid.new_tensor([start for _,start,_ in windows(length)[1:]])
    if not boundaries.numel():
        return torch.zeros_like(grid)
    return (-(grid[...,None]-boundaries).abs().amin(-1)/12).exp()


def history(value):
    return torch.cat((value.mean(1),value[:,-1]-value[:,0]),dim=1).clamp(-8,8)


def optical_features(packet, pair, energy):
    image,origin,maps,_,_=packet
    h,w=image.shape[-2:]
    active=(maps-torch.eye(3,device=image.device)).abs().flatten(1).amax(1)>1.e-7
    if not active.any():
        return torch.zeros(len(image),GEOMETRY,h//TILE,w//TILE,device=image.device)
    guides=projected(maps,origin,h,w).reshape(len(image),2,9,2,h//TILE,w//TILE)*8
    features=[]
    floor=1/255**2
    for guide,homographies in zip(guides.unbind(1),maps.unbind(1),strict=True):
        tile,native=ExposureOperator(homographies,origin,h,w).apply(pair).chunk(2,dim=1)
        change=native-tile
        err=image-tile
        blurred_energy=inner(change,change)
        mismatch=inner(err,err)+inner(image-native,image-native)
        features.extend(((inner(err,change)/(blurred_energy+floor)).tanh(),
                         (2*inner(err,change)-blurred_energy)/(mismatch+floor),
                         (blurred_energy-energy)/(blurred_energy+energy+floor),
                         (guide.square().sum(2).mean(1,keepdim=True).sqrt()/4).tanh()))
    return torch.cat(features,dim=1)*active[:,None,None,None]


def features(packet,pair):
    img,origin,_,sensors,cmds=packet
    tiled,native=pair.chunk(2,dim=1)
    delta=native-tiled
    err=img-tiled
    energy=inner(delta,delta)
    amp=energy.sqrt()
    tile_error=inner(err,err)
    native_error=inner(img-native,img-native)
    h,w=img.shape[-2:]
    yy,xx=torch.meshgrid(torch.arange(h//TILE,device=img.device),torch.arange(w//TILE,device=img.device),indexing='ij')
    x=xx[None,None]*TILE+(TILE-1)/2+origin[:,0,None,None,None]
    y=yy[None,None]*TILE+(TILE-1)/2+origin[:,1,None,None,None]
    high=img-F.avg_pool2d(F.pad(img,(1,1,1,1),mode='replicate'),3,stride=1)
    one=torch.ones_like(energy)
    disagreement=(amp*32).tanh()
    visual=torch.cat((one,x/384-.5,y/216-.5,seam_features(x,384),seam_features(y,216),
                      pool(img.mean(1,keepdim=True))-.5,(inner(high,high).sqrt()*32).tanh(),disagreement,
                      (tile_error.sqrt()*12).tanh(),(native_error.sqrt()*12).tanh(),
                      (inner(err,delta)/(energy+1/255**2)).tanh(),
                      (tile_error-native_error)/(tile_error+native_error+1/255**2)),dim=1)
    optical=optical_features(packet,pair,energy)
    robot=torch.cat((history(sensors),history(cmds)),dim=1)[:,:,None,None]
    return torch.cat((visual,optical,robot*one,robot*disagreement),dim=1)


def blend(pair,alpha):
    tiled,native=pair.chunk(2,dim=1)
    full=alpha.clamp(0,1).repeat_interleave(TILE,2).repeat_interleave(TILE,3)
    return (tiled+full*(native-tiled)).clamp(0,1)


class ContextGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('coef',torch.zeros(len(GROUPS)))

    def forward(self,packet,pair):
        encoded=features(packet,pair)
        return blend(pair,(encoded*self.coef[None,:,None,None]).sum(1,keepdim=True))
