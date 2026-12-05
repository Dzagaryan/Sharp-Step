"""Two-stage overlapping-triplet denoiser following FastDVDnet; the anchor controls causality."""
import torch
from torch import nn

def stage(a,b,stride=1,groups=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=stride,padding=1,groups=groups,bias=False),
        nn.BatchNorm2d(b),nn.ReLU(inplace=True))

def down(a,b):
    return nn.Sequential(stage(a,b,2),stage(b,b),stage(b,b))

def up(a,b):
    return nn.Sequential(stage(a,a),stage(a,a),nn.Conv2d(a,4*b,3,padding=1,bias=False),nn.PixelShuffle(2))

class Triplet(nn.Module):
    def __init__(self,anchor):
        super().__init__()
        self.anchor=anchor
        self.entry=nn.Sequential(stage(12,90,groups=3),stage(90,32))
        self.halfres=down(32,64);self.quarter=down(64,128)
        self.back_half=up(128,64);self.back_full=up(64,32)
        self.finish=nn.Sequential(stage(32,32),nn.Conv2d(32,3,3,padding=1,bias=False))

    def forward(self,frames,noise):
        packed=torch.cat((frames,noise),dim=2).flatten(1,2).contiguous(memory_format=torch.channels_last)
        a=self.entry(packed);b=self.halfres(a)
        restored=self.back_full(b+self.back_half(self.quarter(b)))
        return frames[:,self.anchor]-self.finish(a+restored)

class FiveFrames(nn.Module):
    def __init__(self,centered):
        super().__init__()
        self.anchor=1 if centered else 2
        self.first=Triplet(self.anchor)
        self.second=Triplet(self.anchor)
        for m in self.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,nonlinearity="relu")

    def forward(self,video,sigma):
        n=len(video)
        windows=torch.cat([video[:,i:i+3] for i in range(3)],0)
        levels=torch.cat([sigma[:,i:i+3] for i in range(3)],0)
        middle=torch.stack(self.first(windows,levels).split(n),1)
        return self.second(middle,sigma[:,self.anchor:self.anchor+3])
