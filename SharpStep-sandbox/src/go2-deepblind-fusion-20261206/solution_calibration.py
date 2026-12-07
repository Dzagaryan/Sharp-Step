"""Predict local changes in reconstruction coefficients after the learned camera-exposure correction."""
import torch
from torch import nn
import torch.nn.functional as F

from adapter_features import Inputs, WIDTH, SCALE, conv
from calibrated_exposure import CalibratedExposure
from local_shutter import COUNT, FINE, expand, fine_update

RECIPES = ('solution_rgb', 'solution_matched', 'solution_displaced')


class SolutionCalibration(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in RECIPES:
            raise ValueError(mode)
        self.mode = mode
        self.base = CalibratedExposure('exposure_aligned')
        self.encoding = Inputs()
        packed = WIDTH * (FINE // SCALE)**2
        self.head = nn.Sequential(conv(packed + 3*COUNT, WIDTH, 1), conv(WIDTH, WIDTH),
                                  nn.Conv2d(WIDTH, COUNT, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def initial(self, packet, anchor, target):
        fields, prior, gain, penalty, blurred, optics = self.base.inputs(packet, anchor)
        signals = self.base.encoding(packet, anchor).mixed()
        residual = packet[0] - blurred[:, :3]
        signs = F.pixel_unshuffle((8*residual).tanh(), SCALE)
        delta = .25 * self.base.correction(torch.cat((signals, signs), 1)).tanh()

        def fit(res):
            solution = fine_update(res, blurred[:, 3:], prior, penalty)
            return prior + gain*2*((solution-prior)/2).tanh()

        initial = fit(residual + delta)
        teacher = None if target is None else fit(optics.apply(target)-blurred[:, :3]) - initial
        return fields.unflatten(1, (COUNT, 3)), initial, prior, gain, teacher

    def solve(self, packet, anchor, target=None, enabled=True):
        fields, initial, prior, gain, teacher = self.initial(packet, anchor, target)
        features = F.pixel_unshuffle(self.encoding(packet, anchor).mixed(), FINE//SCALE)
        delta = 2 * self.head(torch.cat((features, initial, prior, gain), 1)).tanh()
        def render(coeff):
            return (fields * expand(coeff, FINE)[:, :, None]).sum(1)
        coeff = initial + delta if enabled else initial
        output = (anchor + render(coeff)).clamp(0, 1)
        if teacher is None:
            return output, None
        if self.mode == 'solution_displaced':
            teacher = teacher.roll(1, dims=3)
        return output, render(delta - teacher).square().mean()

    def forward(self, packet, anchor):
        return self.solve(packet, anchor)[0]

    def training_loss(self, packet, anchor, target):
        supervised = self.mode != 'solution_rgb'
        pred, auxiliary = self.solve(packet, anchor, target if supervised else None)
        loss = (pred - target).square().mean()
        return 100 * (loss if auxiliary is None else loss + auxiliary)
