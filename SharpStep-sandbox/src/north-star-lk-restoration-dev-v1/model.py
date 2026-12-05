"""Single-frame residual restoration and a correspondence-supervised training term."""
import torch
from torch import nn
from torch.nn import functional as F


class Restoration(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Conv2d(7, 8, 3, padding=1, padding_mode="replicate")
        self.output = nn.Conv2d(8, 3, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, raw, wiener, exposure_ms):
        exposure = ((exposure_ms-2)/6).reshape(-1, 1, 1, 1).expand_as(raw[:, :1])
        features = torch.cat([raw, wiener, exposure], dim=1)
        residual = torch.tanh(self.output(F.leaky_relu(self.hidden(features), .1)))
        return (wiener + .1 * residual).clamp(0, 1)


def fidelity(output, target):
    # The supervised region omits the boundary influenced by the extracted patch.
    difference = (output-target)[..., 3:-3, 3:-3]
    return difference.abs().mean() + .15 * .5 * (
        difference.diff(dim=-1).abs().mean() + difference.diff(dim=-2).abs().mean()
    )


def displacement_error(output, target):
    """First-order displacement error of true matched patch pairs, in native pixels."""
    def mono(rgb):
        weights = rgb.new_tensor([.299, .587, .114]).reshape(1, 1, 3, 1, 1)
        return (rgb*weights).sum(dim=2)

    sharp, restored = mono(target), mono(output)
    mid = sharp.mean(dim=1)
    gx = .5 * (mid[:, 4:-4, 5:-3] - mid[:, 4:-4, 3:-5])
    gy = .5 * (mid[:, 5:-3, 4:-4] - mid[:, 3:-5, 4:-4])
    jacobian = torch.stack((gx, gy), dim=-1).flatten(1, 2)
    difference = ((restored[:, 1] - restored[:, 0]) - (sharp[:, 1] - sharp[:, 0]))[:, 4:-4, 4:-4].flatten(1)
    count = jacobian.shape[1]
    transpose = jacobian.transpose(1, 2)
    precision = transpose @ jacobian / count + torch.eye(2, device=jacobian.device)*.0001
    rhs = transpose @ difference.unsqueeze(2) / count
    delta = torch.linalg.solve(precision, rhs).squeeze(2)
    return F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=.25)
