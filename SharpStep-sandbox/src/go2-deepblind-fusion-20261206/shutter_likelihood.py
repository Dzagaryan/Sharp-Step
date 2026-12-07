"""Spatially varying data fidelity for an image and a sensor-conditioned optical observation."""
import torch
from torch import nn
import torch.nn.functional as F

from adapter_features import conv, WIDTH
from frame_adaptation import BLOCK, COUNT, SCALE, FrameAdaptation
from local_shutter import FINE, Optics, expand

RECIPES=('precision_global','precision_spatial')


def shift_inside_tiles(weights):
    b,c,h,w=weights.shape
    return weights.reshape(b,c,h//FINE,FINE,w//FINE,FINE).roll((FINE//2,FINE//2),(3,5)).reshape_as(weights)


def filtered(x):
    # Backward differences include signals crossing the 8×8 tile boundary.
    dx=x-F.pad(x[:,:,:,:-1],(1,0,0,0),mode='replicate')
    dy=x-F.pad(x[:,:,:-1,:],(0,0,1,0),mode='replicate')
    return (x,dx,dy)


def estimate(residual,fields,precision,prior,penalty):
    b,_,h,w=residual.shape
    def tile(x):
        return x.reshape(b,-1,h//FINE,FINE,w//FINE,FINE).permute(0,2,4,1,3,5)
    gram=rhs=0
    for i,(signal,basis) in enumerate(zip(filtered(residual),filtered(fields),strict=True)):
        feat=tile(basis).reshape(b,h//FINE,w//FINE,COUNT,-1)
        wt=tile(precision[:,i:i+1]).expand(-1,-1,-1,3,-1,-1).flatten(3).unsqueeze(-2)
        weighted=feat*wt/(3*FINE*FINE)
        gram=gram+weighted@feat.transpose(-1,-2)
        rhs=rhs+weighted@tile(signal).flatten(3).unsqueeze(-1)
    init=prior.permute(0,2,3,1).unsqueeze(-1)
    identity=torch.eye(COUNT,device=gram.device,dtype=gram.dtype)
    normal=gram+penalty.permute(0,2,3,1).unsqueeze(-1)*identity
    return torch.linalg.solve(normal,rhs-gram@init).squeeze(-1).permute(0,3,1,2)


class Likelihood(FrameAdaptation):
    def __init__(self,recipe):
        super().__init__('fit_observation')
        if recipe not in RECIPES:
            raise ValueError(recipe)
        self.mode=recipe
        self.precision=nn.Sequential(conv(WIDTH+3*SCALE*SCALE,WIDTH),
                                     nn.Conv2d(WIDTH,3*SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        nn.init.zeros_(self.precision[-2].weight)
        nn.init.zeros_(self.precision[-2].bias)

    def restore(self,packet,anchor,rule=None):
        rule=self.mode if rule is None else rule
        context=self.features(packet,anchor)
        state=context.mixed()
        b,_,h,w=anchor.shape
        fields=.18*self.image_fields(state).tanh()
        raw=self.parameters_map(state)
        fine_params=F.avg_pool2d(raw,FINE//SCALE)
        coarse=F.avg_pool2d(raw,BLOCK//SCALE)
        prior=fine_params[:,:COUNT].tanh()
        gain=fine_params[:,COUNT:2*COUNT].tanh()
        penalty=.0001+.0018*fine_params[:,-1:].sigmoid()
        optics=Optics(packet,context,coarse[:,2*COUNT:2*COUNT+2],coarse[:,-2:-1])
        blurred=optics.apply(torch.cat((anchor,fields),dim=1))
        residual=packet[0]-blurred[:,:3]
        evidence=torch.cat((state,F.pixel_unshuffle((8*residual).tanh(),SCALE)),dim=1)
        logits=self.precision(evidence)
        if rule=='precision_global':
            logits=logits.mean((2,3),keepdim=True).expand_as(logits)
        elif rule=='shifted':
            logits=shift_inside_tiles(logits)
        elif rule=='uniform':
            logits=torch.zeros_like(logits)
        elif rule!='precision_spatial':
            raise ValueError(rule)
        # Three positive weights for intensity and its horizontal and vertical differences.
        reliability=(2*logits.tanh()).exp()/3
        change=estimate(residual,blurred[:,3:],reliability,prior,penalty)
        coeff=prior+gain*2*(change/2).tanh()
        image=anchor+(fields.reshape(b,COUNT,3,h,w)*expand(coeff,FINE)[:,:,None]).sum(1)
        return image.clamp(0,1)

    def forward(self,packet,anchor):
        return self.restore(packet,anchor)

