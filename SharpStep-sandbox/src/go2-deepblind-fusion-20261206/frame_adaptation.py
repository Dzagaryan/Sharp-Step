"""Fit three image-specific radiance corrections from the observed exposure at inference time."""
import torch
from torch import nn
import torch.nn.functional as F
from adapter_features import Inputs,WIDTH,SCALE,conv
from exposure_operator import ExposureOperator

BLOCK=24
COUNT=3
PROGRAMS=('fit_observation','fit_shifted_observation')


def blocks(values):
    b,c,h,w=values.shape
    return values.reshape(b,c,h//BLOCK,BLOCK,w//BLOCK,BLOCK).permute(0,2,4,1,3,5)


def spread(values):
    return values.repeat_interleave(BLOCK,2).repeat_interleave(BLOCK,3)


def shift_tiles(image):
    s=blocks(image).roll(BLOCK//2,dims=5)
    return s.permute(0,3,1,4,2,5).reshape_as(image)


def average(image,size):
    return F.avg_pool2d(F.pad(image,(size//2,)*4,mode='replicate'),size,1)


def update(observed,restored,fields,prior,penalty):
    b,_,h,w=observed.shape
    basis=blocks(fields).reshape(b,h//BLOCK,w//BLOCK,COUNT,-1)
    rhs=blocks(observed-restored).flatten(3).unsqueeze(-1)
    initial=prior.permute(0,2,3,1).unsqueeze(-1)
    n=basis.shape[-1]
    gram=(basis@basis.transpose(-1,-2))/n
    moment=(basis@rhs)/n-gram@initial
    eye=torch.eye(COUNT,device=gram.device,dtype=gram.dtype)
    gram=gram+penalty.permute(0,2,3,1).unsqueeze(-1)*eye
    change=torch.linalg.solve(gram,moment)
    return change.squeeze(-1).permute(0,3,1,2)


class FrameAdaptation(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in PROGRAMS:
            raise ValueError(mode)
        self.mode=mode
        self.features=Inputs()
        self.image_fields=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,COUNT*3*SCALE*SCALE,3,padding=1),
                                        nn.PixelShuffle(SCALE))
        self.parameters_map=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,COUNT*2+4,1))
        nn.init.zeros_(self.parameters_map[-1].weight)
        nn.init.zeros_(self.parameters_map[-1].bias)

    def restore(self,packet,anchor,adapt=True):
        observed,origin,motion,_,_=packet
        context=self.features(packet,anchor)
        state=context.mixed()
        b,_,h,w=anchor.shape
        if h%BLOCK or w%BLOCK:
            raise ValueError('The Go2 frame must contain complete 24-pixel blocks')
        # A nonzero starting basis makes the gradient of the zero-initialised gains observable.
        fields=.18*self.image_fields(state).tanh()
        params=F.avg_pool2d(self.parameters_map(state),BLOCK//SCALE)
        prior,gains,scales,trust,reg=torch.split(params,[COUNT,COUNT,2,1,1],dim=1)
        prior=prior.tanh()
        weights=prior
        if adapt:
            bank=torch.cat((anchor,fields),dim=1)
            visual_mix=spread(scales.softmax(1))
            optical=visual_mix[:,:1]*average(bank,3)+visual_mix[:,1:]*average(bank,9)
            if context.available[:,0].any():
                physical=ExposureOperator(motion[:,0,::2],origin,h,w).apply(bank)
                reliability=spread(trust.sigmoid())*context.available[:,0,None,None,None]
                optical=optical+reliability*(physical-optical)
            observed_for_fit=shift_tiles(observed) if self.mode==PROGRAMS[1] else observed
            change=update(observed_for_fit,optical[:,:3],optical[:,3:],prior,.0001+.0018*reg.sigmoid())
            weights=prior+gains.tanh()*2*(change/2).tanh()
        delta=(fields.view(b,COUNT,3,h,w)*spread(weights)[:,:,None]).sum(1)
        return (anchor+delta).clamp(0,1)

    def forward(self,packet,anchor):
        return self.restore(packet,anchor,True)
