"""Use delivered robot signals to choose local amplitudes and signs of four sharp RGB residuals."""
import torch
from torch import nn
import torch.nn.functional as F
from sharp_choices import TILE, projected

RECIPES=('tile_bounded','pixel_bounded','tile_signed','pixel_signed')


def temporal(channels):
    return nn.Sequential(nn.Conv1d(channels,16,3,padding=1),nn.SiLU(),
                         nn.Conv1d(16,12,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(120,24))


class DetailMixture(nn.Module):
    def __init__(self,recipe):
        super().__init__()
        if recipe not in RECIPES:raise ValueError(recipe)
        self.tile=recipe.startswith('tile_')
        self.radius=2.5 if recipe.endswith('_signed') else .5
        self.visual=nn.Sequential(nn.Conv2d(30,24,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU())
        self.motion=nn.Sequential(nn.Conv2d(36,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,1))
        self.sensor=temporal(50)
        self.command=temporal(21)
        self.condition=nn.Linear(48,48)
        self.readout=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,9,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        with torch.no_grad():self.readout[-1].bias[0]=2.

    def coefficients(self,scores):
        if self.tile:scores=F.avg_pool2d(scores,TILE,TILE)
        probability=scores[:,:5].softmax(1)
        amplitude=.5+self.radius*(scores[:,5:]/self.radius).tanh()
        return probability[:,1:]*amplitude

    def forward(self,packet,candidates):
        image,origin,maps,s,c=packet
        anchor=candidates[:,0]
        pair=torch.cat((image,anchor),1)
        dx=F.pad(pair[:,:,:,1:]-pair[:,:,:,:-1],(0,1,0,0))
        dy=F.pad(pair[:,:,1:]-pair[:,:,:-1],(0,0,0,1))
        delta=candidates[:,1:]-candidates[:,:1]
        features=self.visual(torch.cat((pair,dx*4,dy*4,delta.flatten(1,2)*8),1))
        local=self.motion(projected(maps,origin,*image.shape[-2:]))
        local=F.interpolate(local,size=image.shape[-2:],mode='bilinear',align_corners=False)
        signals=torch.cat((self.sensor(s.transpose(1,2)),self.command(c.transpose(1,2))),1)
        gain,bias=self.condition(signals).chunk(2,dim=1)
        features=(features+local)*(1+gain.tanh()[:,:,None,None])+bias[:,:,None,None]
        coeff=self.coefficients(self.readout(features))
        if self.tile:coeff=F.interpolate(coeff,size=image.shape[-2:],mode='nearest')
        return (anchor+(coeff[:,:,None]*delta).sum(1)).clamp(0,1)
