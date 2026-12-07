"""Estimate one exposure integral per color from causal features, then apply a learned confidence at each pixel."""
import torch
from torch import nn
from adapter_features import Inputs, WIDTH, SCALE, conv
from photometric_integral import EPS


class IntegratedRadiometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoding=Inputs()
        self.head=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,4*SCALE*SCALE,3,padding=1),nn.PixelShuffle(SCALE))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def estimate(self,packet,anchor):
        f=self.encoding(packet,anchor)
        raw=self.head(f.mixed())
        correction=2*raw[:,:3].tanh()
        gate=raw[:,3:].sigmoid()
        proxy=(packet[0]+EPS).log()-(anchor+EPS).log()
        estimate=proxy+correction
        restored=anchor+gate*(anchor+EPS)*torch.expm1(-correction)
        return restored.clamp(0,1),estimate

    def forward(self,packet,anchor):
        return self.estimate(packet,anchor)[0]
