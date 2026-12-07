"""A motion-conditioned estimate of time-resolved log irradiance for reconstructing the middle exposure."""
import torch
from torch import nn
import torch.nn.functional as F

from detail_mixture import temporal

EPS = 1 / 255


def centered_log(increments):
    early, before, after, late = increments.unbind(1)
    return torch.stack((-early - before, -before, torch.zeros_like(before), after, after + late), 1)


def relative_mean(log_ratio):
    weights = log_ratio.new_tensor([1, 4, 2, 4, 1]).view(1, 5, 1, 1, 1) / 12
    return (weights * log_ratio.clamp(-8, 8).exp()).sum(1)


def pull_grid(matrices, origin, height, width):
    yy, xx = torch.meshgrid(torch.arange(height, device=origin.device, dtype=origin.dtype),
                            torch.arange(width, device=origin.device, dtype=origin.dtype), indexing='ij')
    xy = origin[:, :, None] + torch.stack((xx.flatten(), yy.flatten()))[None]
    homogeneous = torch.cat((xy, torch.ones_like(xy[:, :1])), 1)
    points = torch.linalg.solve(matrices, homogeneous[:, None])
    coords = points[:, :, :2] / points[:, :, 2:].clamp_min(.01) - origin[:, None, :, None]
    scale = origin.new_tensor([2 / width, 2 / height])[None, None, :, None]
    return ((coords + .5) * scale - 1).transpose(2, 3).reshape(len(origin), 5, height, width, 2)


class PhotometricIntegral(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(6, 16, 5, padding=2), nn.SiLU(),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
        self.sensors = temporal(50)
        self.commands = temporal(21)
        self.condition = nn.Linear(48, 32)
        self.depth = nn.Conv2d(16, 1, 1)
        self.estimate = nn.Sequential(nn.Conv2d(28, 24, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
                                      nn.Conv2d(24, 13, 1))
        nn.init.zeros_(self.estimate[-1].weight)
        nn.init.zeros_(self.estimate[-1].bias)

    def restore(self, packet, anchor):
        image, origin, maps, sensors, commands = packet
        b, _, h, w = image.shape
        visual = self.visual(torch.cat((image, anchor), 1))
        packet_features = torch.cat((self.sensors(sensors.transpose(1, 2)), self.commands(commands.transpose(1, 2))), 1)
        scale, bias = self.condition(packet_features).chunk(2, 1)
        visual = visual * (1 + scale.tanh()[:, :, None, None]) + bias[:, :, None, None]
        depth = self.depth(visual).sigmoid().permute(0, 2, 3, 1)[:, None]
        identity = torch.eye(3, device=image.device, dtype=image.dtype)
        nodes = identity + (maps[:, :, ::2] - identity) * (47 / 48)
        grid = depth * pull_grid(nodes[:, 0], origin, h, w) + (1 - depth) * pull_grid(nodes[:, 1], origin, h, w)
        # Stack time along output height: each location samples independently from the same reference.
        views = F.grid_sample(anchor, grid.reshape(b, 5 * h, w, 2), align_corners=False, padding_mode='border')
        views = views.reshape(b, 3, 5, h, w).transpose(1, 2)
        geometric = (views + EPS).log().diff(dim=1)
        adjustment = self.estimate(torch.cat((visual, geometric.flatten(1, 2)), 1))
        increments = geometric + .75 * adjustment[:, :12].reshape(b, 4, 3, h, w).tanh()
        log_ratio = centered_log(increments)
        candidate = (image + EPS) / relative_mean(log_ratio) - EPS
        restored = (anchor + adjustment[:, 12:].tanh() * (candidate - anchor)).clamp(0, 1)
        return restored, log_ratio

    def forward(self, packet, anchor):
        return self.restore(packet, anchor)[0]
