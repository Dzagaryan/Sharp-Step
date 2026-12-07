"""Preserve a trained RGB restoration and add physical edge alternatives without replacing its visual proposals."""
import torch
from torch import nn
import torch.nn.functional as F

from adapter_features import Inputs, WIDTH, SCALE, conv
from choice_cache import SEED
from edge_profiles import EdgeProfile, FIELDS, PROFILES, TILE, extract, reconstruct
from edge_profile_cache import ROOT as EDGE, ProfileData


def rgb_packet(packet):
    image,origin,path,sensors,commands=packet
    return image,origin,torch.eye(3,device=image.device).expand_as(path),torch.zeros_like(sensors),torch.zeros_like(commands)


class NestedData(ProfileData):
    def profiles(self,picks,sources,side=None):
        image=super().profiles(picks,['rgb']*len(picks),side)
        geom=super().profiles(picks,sources,side) if 'path' in sources else image
        return image,geom


class NestedEdge(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference=EdgeProfile('edge_central')
        file=EDGE/'fits'/f'edge_central-rgb-{SEED}'/'best.pt'
        self.reference.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        self.reference.requires_grad_(False)
        self.features=Inputs()
        self.candidates=conv(2*PROFILES*3*SCALE*SCALE,WIDTH)
        self.geometry=conv(PROFILES*FIELDS,WIDTH,1)
        self.head=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,2*PROFILES*SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def decode(self,packet,anchor,parameters):
        rgb,physical=parameters
        with torch.no_grad():
            base=self.reference.decode(rgb_packet(packet),anchor,rgb)
            visual=reconstruct(rgb,'edge_central')
            guided=reconstruct(physical,'edge_central')
            directions=torch.cat((visual-base[:,None],guided-visual),dim=1)
        features=self.features(packet,base).mixed()
        visual=self.candidates(F.pixel_unshuffle(directions.flatten(1,2),SCALE))
        change=(physical.float()-rgb.float()).flatten(3).permute(0,3,1,2)
        profile=self.geometry(change).repeat_interleave(TILE//SCALE,2).repeat_interleave(TILE//SCALE,3)
        alpha=self.head(features+visual+profile).tanh()/PROFILES
        return (base+(alpha[:,:,None]*directions).sum(1)).clamp(0,1)

    def forward(self,packet,anchor):
        return self.decode(packet,anchor,(extract(rgb_packet(packet)),extract(packet)))
