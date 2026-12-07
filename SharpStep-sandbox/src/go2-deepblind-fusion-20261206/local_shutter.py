"""Estimate fine RGB correction coefficients from measurements available at shutter closure."""
import torch
import torch.nn.functional as F

from exposure_operator import ExposureOperator
from frame_adaptation import BLOCK, COUNT, SCALE, FrameAdaptation, average, spread, update

FINE = 8
PROGRAMS = ('local_independent', 'local_coarse_prior', 'local_transport')
COARSE_FRACTION = .5
CG_STEPS = 4


def expand(values, stride):
    return values.repeat_interleave(stride, 2).repeat_interleave(stride, 3)


def fine_update(residual, blurred_fields, center, penalty):
    """Independent ridge fits on 8×8 tiles, treating coefficients as constant inside the optical footprint."""
    b, _, h, w = blurred_fields.shape
    def tile(x):
        return x.reshape(b, -1, h//FINE, FINE, w//FINE, FINE).permute(0, 2, 4, 1, 3, 5)
    basis = tile(blurred_fields).reshape(b, h//FINE, w//FINE, COUNT, -1)
    n = basis.shape[-1]
    gram = basis @ basis.transpose(-1, -2) / n
    initial = center.permute(0, 2, 3, 1).unsqueeze(-1)
    rhs = basis @ tile(residual).flatten(3).unsqueeze(-1) / n - gram @ initial
    identity = torch.eye(COUNT, device=gram.device, dtype=gram.dtype)
    normal = gram + penalty.permute(0, 2, 3, 1).unsqueeze(-1)*identity
    return center + torch.linalg.solve(normal, rhs).squeeze(-1).permute(0, 3, 1, 2)


def mean_adjoint(y, size):
    """Transpose a stride-one 2D mean with replicated boundaries, including corner multiplicities."""
    radius = size//2
    wide = F.avg_pool2d(F.pad(y, (2*radius,)*4), size, 1)
    first = wide[..., :radius+1].sum(-1, keepdim=True)
    last = wide[..., -radius-1:].sum(-1, keepdim=True)
    horizontal = torch.cat((first, wide[..., radius+1:-radius-1], last), dim=-1)
    top = horizontal[:, :, :radius+1].sum(2, keepdim=True)
    bottom = horizontal[:, :, -radius-1:].sum(2, keepdim=True)
    return torch.cat((top, horizontal[:, :, radius+1:-radius-1], bottom), dim=2)


class Optics:
    def __init__(self, packet, context, scales, trust):
        _, origin, motion, _, _ = packet
        h, w = packet[0].shape[-2:]
        self.mix = spread(scales.softmax(1))
        self.reliability = spread(trust.sigmoid()) * context.available[:, 0, None, None, None]
        self.path = ExposureOperator(motion[:, 0, ::2], origin, h, w) if context.available[:, 0].any() else None

    def apply(self, x):
        visual = self.mix[:, :1]*average(x, 3) + self.mix[:, 1:]*average(x, 9)
        if self.path is None:
            return visual
        return visual + self.reliability*(self.path.apply(x)-visual)

    def adjoint(self, y):
        visual = y if self.path is None else y*(1-self.reliability)
        result = mean_adjoint(visual*self.mix[:, :1], 3) + mean_adjoint(visual*self.mix[:, 1:], 9)
        if self.path is not None:
            # Multiple shutter samples can address one source pixel. Unordered
            # CUDA additions can straddle an RGB8 rounding threshold after CG.
            previous = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                physical = self.path.adjoint(y*self.reliability)
            finally:
                torch.use_deterministic_algorithms(previous, warn_only=warn_only)
            result = result + physical
        return result


class Transport:
    """Apply the shutter after mixing spatial fields. One coefficient can affect neighbouring observed tiles."""
    def __init__(self, fields, optics):
        b, _, h, w = fields.shape
        self.fields = fields.reshape(b, COUNT, 3, h, w)
        self.optics = optics

    def apply(self, coeff):
        image = (self.fields*expand(coeff, FINE)[:, :, None]).sum(1)
        return self.optics.apply(image)

    def adjoint(self, residual):
        aligned = self.optics.adjoint(residual)
        return F.avg_pool2d((self.fields*aligned[:, None]).mean(2), FINE)

    def solve(self, observed_residual, center, penalty):
        # The adjoint above includes division by the 3*8*8 scalar observations per tile.
        residual = self.adjoint(observed_residual-self.apply(center))
        direction = residual
        power = residual.square().sum((1, 2, 3), keepdim=True)
        solution = center
        for _ in range(CG_STEPS):
            action = self.adjoint(self.apply(direction)) + penalty*direction
            denom = (direction*action).sum((1, 2, 3), keepdim=True)
            alpha = power/denom.clamp_min(1.e-24)
            solution = solution + alpha*direction
            residual = residual-alpha*action
            next_power = residual.square().sum((1, 2, 3), keepdim=True)
            direction = residual + next_power/power.clamp_min(1.e-24)*direction
            power = next_power
        return solution


class LocalShutter(FrameAdaptation):
    def __init__(self, mode):
        if mode not in PROGRAMS:
            raise ValueError(mode)
        super().__init__('fit_observation')
        self.mode = mode

    def restore(self, packet, anchor, adapt=True):
        context = self.features(packet, anchor)
        state = context.mixed()
        b, _, h, w = anchor.shape
        if h % BLOCK or w % BLOCK:
            raise ValueError('The Go2 frame must contain complete 24×24 coarse tiles')
        fields = .18*self.image_fields(state).tanh()
        params = F.avg_pool2d(self.parameters_map(state), BLOCK//SCALE)
        prior, gain, scales, trust, ridge = params.split([COUNT, COUNT, 2, 1, 1], dim=1)
        prior = prior.tanh()
        fine_prior = expand(prior, BLOCK//FINE)
        coeff = fine_prior
        if adapt:
            optics = Optics(packet, context, scales, trust)
            blurred = optics.apply(torch.cat((anchor, fields), dim=1))
            blurred_anchor, blurred_fields = blurred.split([3, COUNT*3], dim=1)
            residual = packet[0] - blurred_anchor
            penalty = .0001 + .0018*ridge.sigmoid()
            center = fine_prior
            if self.mode != 'local_independent':
                coarse = update(packet[0], blurred_anchor, blurred_fields, prior, penalty)
                center = expand(prior+COARSE_FRACTION*coarse, BLOCK//FINE)
            fine_penalty = expand(penalty, BLOCK//FINE)
            if self.mode == 'local_transport':
                estimate = Transport(fields, optics).solve(residual, center, fine_penalty)
            else:
                estimate = fine_update(residual, blurred_fields, center, fine_penalty)
            coeff = fine_prior + expand(gain.tanh(), BLOCK//FINE)*2*((estimate-fine_prior)/2).tanh()
        delta = (fields.reshape(b, COUNT, 3, h, w)*expand(coeff, FINE)[:, :, None]).sum(1)
        return (anchor+delta).clamp(0, 1)

