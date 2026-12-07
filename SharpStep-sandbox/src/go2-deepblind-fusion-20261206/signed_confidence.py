"""A per-pixel three-way decision for a frozen physically predicted color correction."""
import torch
from torch import nn
import torch.nn.functional as F

from adapter_features import Inputs, WIDTH, SCALE, conv
from photometric_integral import EPS, relative_mean


def candidate(model,packet,anchor):
    _,log=model.restore(packet,anchor)
    return ((packet[0]+EPS)/relative_mean(log)-EPS-anchor).half().float()


class SignedConfidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=Inputs()
        self.candidate=conv(3*SCALE*SCALE,WIDTH)
        self.head=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,3*SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def estimate(self,packet,anchor,direction):
        f=self.encode(packet,anchor)
        d=self.candidate(F.pixel_unshuffle(direction.clamp(-2,2),SCALE))
        logits=self.head(f.mixed()+d)
        probs=logits.softmax(1)
        alpha=probs[:,2:]-probs[:,:1]
        return (anchor+alpha*direction).clamp(0,1),logits

    def forward(self,packet,anchor,direction):
        return self.estimate(packet,anchor,direction)[0]


def loss(mode,out,logits,anchor,direction,ref):
    mse=(out-ref).square().mean()
    if mode=='signed_rgb_loss':
        return mse*100
    norm=direction.square().sum(1,keepdim=True)
    desired=((direction*(ref-anchor)).sum(1,keepdim=True)/norm.clamp_min(1.e-12)).clamp(-1,1)
    target=torch.cat(((-desired).clamp_min(0),1-desired.abs(),desired.clamp_min(0)),1)
    weight=norm/(norm+.0027)
    if mode=='signed_shifted_target':
        target=target.roll((16,-24),dims=(-2,-1))
        weight=weight.roll((16,-24),dims=(-2,-1))
    entropy=-(target*logits.log_softmax(1)).sum(1,keepdim=True)
    return 100*(mse+.002*(weight*entropy).mean())
