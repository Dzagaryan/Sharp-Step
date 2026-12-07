"""Learn the correction from the recorded exposure to the observation assumed by a frozen adaptive deblurrer."""
import torch
from itertools import chain
from torch import nn
import torch.nn.functional as F

from adapter_features import Inputs, WIDTH, conv
from frame_adaptation import BLOCK, COUNT, SCALE, FrameAdaptation
from local_shutter import FINE, Optics, expand, fine_update
from shutter_likelihood import shift_inside_tiles

RECIPES=('exposure_rgb_loss','exposure_aligned','exposure_displaced')


class CalibratedExposure(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in RECIPES:
            raise ValueError(mode)
        self.mode=mode
        # Preserve the numerical kernel used by the original RGB8 scorer. The
        # frozen branch runs under no_grad and is excluded from the optimizer.
        self.frozen=FrameAdaptation('fit_observation')
        self.encoding=Inputs()
        self.correction=nn.Sequential(conv(WIDTH+3*SCALE*SCALE,WIDTH),
                  conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,3*SCALE*SCALE,3,padding=1),nn.PixelShuffle(SCALE))
        nn.init.zeros_(self.correction[-2].weight)
        nn.init.zeros_(self.correction[-2].bias)

    def learned_parameters(self):
        return chain(self.encoding.parameters(),self.correction.parameters())

    def inputs(self,packet,anchor):
        with torch.no_grad():
            core=self.frozen
            context=core.features(packet,anchor)
            state=context.mixed()
            fields=.18*core.image_fields(state).tanh()
            params=F.avg_pool2d(core.parameters_map(state),BLOCK//SCALE)
            prior,gain,scales,trust,ridge=params.split([COUNT,COUNT,2,1,1],1)
            optics=Optics(packet,context,scales,trust)
            blurred=optics.apply(torch.cat((anchor,fields),1))
            prior=expand(prior.tanh(),BLOCK//FINE)
            gain=expand(gain.tanh(),BLOCK//FINE)
            penalty=expand(.0001+.0018*ridge.sigmoid(),BLOCK//FINE)
        return fields,prior,gain,penalty,blurred,optics

    def calibrate(self,packet,anchor,rule='native'):
        fields,prior,gain,penalty,blurred,optics=self.inputs(packet,anchor)
        observed=packet[0]
        state=self.encoding(packet,anchor).mixed()
        residual=observed-blurred[:,:3]
        signs=F.pixel_unshuffle((8*residual).tanh(),SCALE)
        delta=.25*self.correction(torch.cat((state,signs),1)).tanh()
        if rule=='off':
            delta=torch.zeros_like(delta)
        elif rule=='shifted':
            delta=shift_inside_tiles(delta)
        elif rule!='native':
            raise ValueError(rule)
        fit=fine_update(residual+delta,blurred[:,3:],prior,penalty)
        coeff=prior+gain*2*((fit-prior)/2).tanh()
        b,_,h,w=anchor.shape
        image=(anchor+(fields.reshape(b,COUNT,3,h,w)*expand(coeff,FINE)[:,:,None]).sum(1)).clamp(0,1)
        return image,delta,optics

    def forward(self,packet,anchor):
        return self.calibrate(packet,anchor)[0]

    def training_loss(self,packet,anchor,target):
        pred,delta,optics=self.calibrate(packet,anchor)
        loss=(pred-target).square().mean()
        if self.mode!='exposure_rgb_loss':
            with torch.no_grad():
                required=optics.apply(target)-packet[0]
                if self.mode=='exposure_displaced':
                    required=shift_inside_tiles(required)
            loss=loss+.25*(delta-required).square().mean()
        return 100*loss

