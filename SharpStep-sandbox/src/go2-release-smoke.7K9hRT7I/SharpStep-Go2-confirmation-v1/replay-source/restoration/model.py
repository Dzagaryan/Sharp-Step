"""Causal temporal restoration from RGB frames and synchronized robot telemetry."""

import torch
from torch import nn


MODES = ("image", "imu", "full")
HISTORY_FRAMES = 3
SENSOR_COUNT = 3 * 37


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1)
        self.second = nn.Conv2d(width, width, 3, padding=1)
        self.activation = nn.SiLU()

    def forward(self, x, scale, bias):
        hidden = self.first(x) * (1 + .1 * torch.tanh(scale)) + .1 * bias
        return x + self.second(self.activation(hidden))


class RestorationNet(nn.Module):
    def __init__(self, width=32, blocks=4):
        super().__init__()
        self.width = width
        self.stem = nn.Conv2d(3 * HISTORY_FRAMES + 1, width, 3, padding=1)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(blocks))
        self.condition = nn.Sequential(
            nn.Linear(SENSOR_COUNT, 48), nn.SiLU(), nn.Linear(48, 2 * width * blocks)
        )
        self.output = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, images, sensors, row):
        """Images have channels for the current, previous, and second previous RGB frames."""
        x = self.stem(torch.cat((images, row.expand(-1, 1, -1, images.shape[-1])), dim=1))
        adjustments = self.condition(sensors).reshape(len(images), len(self.blocks), 2, self.width, 1, 1)
        for index, block in enumerate(self.blocks):
            x = block(x, adjustments[:, index, 0], adjustments[:, index, 1])
        return images[:, :3] + self.output(x)


def normalize_sensor(sensor, mean, std, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown sensor mode {mode}")
    normalized = ((sensor - mean) / std).clamp(-8, 8)
    if mode == "image":
        normalized = torch.zeros_like(normalized)
    elif mode == "imu":
        normalized = torch.cat((normalized[..., :6], torch.zeros_like(normalized[..., 6:])), dim=-1)
    return normalized.flatten(start_dim=1)


def image_batch(array, device):
    return torch.as_tensor(array, device=device).permute(0, 3, 1, 2).float().div_(255).contiguous(
        memory_format=torch.channels_last
    )


def row_batch(top, pixels, rows, device):
    first = torch.as_tensor(top, device=device, dtype=torch.float32).reshape(-1, 1)
    row = (first + torch.arange(pixels, device=device)) * (2.0 / (rows - 1)) - 1.0
    return row[:, None, :, None]
