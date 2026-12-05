"""Causal row rectification and neural restoration on the same camera model as the benchmark."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from exposure_scene import FOCAL_PX, WIDTH
from model import HISTORY_FRAMES, ResidualBlock


class MotionFields(nn.Module):
    """Build source grids and exposure motion from center-relative camera trajectories."""

    def __init__(self, height, width, exposure_s, readout_s, depth=1.5, trajectory_span_s=None):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        identity = torch.stack((x, y), dim=-1).float()
        center = torch.tensor([(width - 1) / 2, (height - 1) / 2])
        focal = FOCAL_PX * width / WIDTH
        points = depth * torch.cat((torch.ones_like(identity[..., :1]), (center - identity) / focal), dim=-1)
        self.register_buffer("identity", identity)
        self.register_buffer("center", center)
        self.register_buffer("points", points)
        self.height = height
        self.focal = focal
        self.depth_m = depth
        self.readout_s = readout_s
        self.exposure_s = exposure_s
        self.span_s = exposure_s + readout_s if trajectory_span_s is None else trajectory_span_s

    def project(self, pose, t, points=None):
        """Project fixed-depth reference points at individual source timestamps."""
        bands = pose.shape[1] - 1
        band = ((t / self.span_s + .5) * bands).clamp(0, bands)
        lower = band.to(torch.long).clamp(max=bands - 1)
        batch = torch.arange(len(pose), device=pose.device)[:, None, None]
        a, b = pose[batch, lower], pose[batch, lower + 1]
        frame = a.lerp(b, (band - lower)[..., None])
        relative = (self.points if points is None else points) - frame[..., :3]
        axis = frame[..., 3:]
        norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        perpendicular = torch.linalg.cross(axis, relative)
        inverted = (relative - torch.sinc(norm / math.pi) * perpendicular
                    + .5 * torch.sinc(norm / (2 * math.pi)).square() * torch.linalg.cross(axis, perpendicular))
        return self.center - self.focal * inverted[..., 1:] / inverted[..., :1].clamp_min(.1)

    def row_time(self, row):
        return (row.clamp(0, self.height - 1) / (self.height - 1) - .5) * self.readout_s

    def grid(self, pose, points=None):
        row = self.identity[..., 1].expand(len(pose), -1, -1)
        for _ in range(4):
            source = self.project(pose, self.row_time(row), points)
            row = source[..., 1]
        return source

    def forward(self, frames, pose, rectify=True, oracle_depth=None):
        points = None if oracle_depth is None else self.points * (oracle_depth[..., None] / self.depth_m)
        source = self.grid(pose, points)
        timing = self.row_time(source[..., 1])
        early = self.project(pose, timing - self.exposure_s / 2, points)
        late = self.project(pose, timing + self.exposure_s / 2, points)
        fields = torch.cat((source - self.identity, late - early), dim=-1).permute(0, 3, 1, 2)
        if rectify:
            normalized = source / self.center - 1
            frames = F.grid_sample(frames, normalized, mode="bilinear", padding_mode="border", align_corners=True)
        return frames, fields


class DeblurNet(nn.Module):
    def __init__(self, width=24, blocks=4, motion_channels=4):
        super().__init__()
        self.stem = nn.Conv2d(3 * HISTORY_FRAMES + motion_channels + 1, width, 3, padding=1)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(blocks))
        self.output = nn.Conv2d(width, 3, 3, padding=1)
        self.register_buffer("neutral", torch.zeros(1))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, video, fields, row):
        hidden = self.stem(torch.cat((video, fields / 4, row.expand(-1, 1, -1, video.shape[-1])), dim=1))
        for block in self.blocks:
            hidden = block(hidden, self.neutral, self.neutral)
        return video[:, :3] + self.output(hidden)


def mode_channels(mode):
    return 7 if mode.startswith("guided_") else 4


def motion_mode(mode):
    name = mode.removeprefix("guided_")
    return "imu_command" if name == "direct_imu_command" else name


def current_guidance(frame, pose, physical, mode, oracle_depth=None):
    if motion_mode(mode) == "image":
        return frame, frame.new_zeros(len(frame), mode_channels(mode), *frame.shape[-2:])
    warped, fields = physical(frame, pose, rectify=mode != "direct_imu_command", oracle_depth=oracle_depth)
    if mode.startswith("guided_"):
        # Keep the unresampled frame on the residual path. Geometry is optional evidence.
        return frame, torch.cat((fields, 4 * (warped - frame)), dim=1)
    return warped, fields


def prepare_frames(images, trajectory, motion_fields, mode, oracle_depth=None):
    """Use only the current and two previous frames, each with its own available motion."""
    batch, history, _, height, width = images.shape
    if mode == "image" or mode.startswith("guided_"):
        _, fields = current_guidance(images[:, 0], trajectory[:, 0], motion_fields, mode, oracle_depth)
        return images.reshape(batch, 3 * history, height, width), fields
    rgb, fields = motion_fields(images.flatten(0, 1), trajectory.flatten(0, 1),
                                rectify=mode != "direct_imu_command")
    return rgb.reshape(batch, 3 * history, height, width), fields.reshape(batch, history, 4, height, width)[:, 0]
