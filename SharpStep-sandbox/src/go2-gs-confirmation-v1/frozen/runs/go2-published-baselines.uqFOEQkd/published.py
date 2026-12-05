"""Run author checkpoints with calibrated Go2 inputs."""

from functools import lru_cache
from pathlib import Path
from types import ModuleType
import sys

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exposure_scene import FOCAL_PX, WIDTH


HERE = Path(__file__).resolve().parent


def add_path(path):
    sys.path.insert(0, str(path))


def camera_matrix(height, width):
    focal = FOCAL_PX * width / WIDTH
    return np.array([[focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.]])


def imu_at(data, case, ready, times, components):
    measured = data[f"{case}_measured"]
    received = np.searchsorted(data[f"{case}_delivered"], ready + 1e-10, side="right")
    if received < 2:
        raise ValueError("Insufficient arrived IMU samples")
    values = data[f"{case}_imu"][:received, :components]
    return np.stack([np.interp(times, measured[:received], x) for x in values.T], axis=-1)


@lru_cache(maxsize=1)
def gyro_helpers():
    # NumPy 1.24 removed np.float. Keep the author's integration and map generation.
    source = (HERE / "DeepGyro/preprocess/utils.py").read_text().replace("dtype=np.float)", "dtype=float)")
    module = ModuleType("deepgyro_preprocess")
    exec(compile(source, "DeepGyro/preprocess/utils.py", "exec"), module.__dict__)
    return module


def gyro_maps(data, case, variant, extent, size):
    height, width = size
    exposure, readout = extent
    intrinsics = camera_matrix(height, width)
    helper = gyro_helpers()
    step = readout / (height - 1) if readout else exposure / height
    intervals = round(exposure / step)
    input_time = np.arange(intervals + (height if readout else 1) + 1) * step
    result = []
    for center, ready in zip(data["reference_s"], data[f"{variant}_ready"], strict=True):
        query = center - (exposure + readout) / 2 + input_time
        gyro = imu_at(data, case, ready, query, 3)
        rotation = helper.computeRotations(gyro, query)
        if readout == 0:
            end = rotation[:, :, intervals - 1]
            first = np.repeat(np.eye(3)[:, :, None], height, axis=2)
            second = np.repeat(end[:, :, None], height, axis=2)
            rotation = np.concatenate((first, second), axis=2)
        maps = helper.computeBlurfield(rotation, intrinsics, intervals, height, width)
        result.append(np.stack(maps))
    return np.stack(result)


class DeepGyro(nn.Module):
    """PyTorch inference for the published Keras U-Net and HDF5 weights."""

    def __init__(self, file):
        super().__init__()
        with h5py.File(file) as archive:
            weights = archive["model_weights"]
            layers = [weights[name] for name in weights.attrs["layer_names"] if len(weights[name].attrs["weight_names"])]
            self.layers = nn.ModuleList()
            for layer in layers:
                kernel, bias = (layer[name][:] for name in layer.attrs["weight_names"])
                height, width, a, b = kernel.shape
                if "transpose" in layer.name:
                    conv = nn.ConvTranspose2d(b, a, (height, width), stride=2)
                else:
                    conv = nn.Conv2d(a, b, (height, width), padding=(height // 2, width // 2))
                conv.weight.data.copy_(torch.from_numpy(kernel.transpose(3, 2, 0, 1).copy()))
                conv.bias.data.copy_(torch.from_numpy(bias))
                self.layers.append(conv)
        if len(self.layers) != 23:
            raise ValueError(f"Unexpected number of layers in {file}")

    def forward(self, x):
        skip = []
        for start in range(0, 10, 2):
            x = self.layers[start + 1](self.layers[start](x).relu()).relu()
            if start < 8:
                skip.append(x)
                x = F.max_pool2d(x, 2)
        for start, encoder in zip(range(10, 22, 3), reversed(skip), strict=True):
            x = self.layers[start](x)
            height, width = encoder.shape[-2:]
            x = F.pad(x, (0, width - x.shape[-1], 0, height - x.shape[-2]))
            x = torch.cat((x, encoder), dim=1)
            x = self.layers[start + 2](self.layers[start + 1](x).relu()).relu()
        return self.layers[-1](x)


def gyro_author_png(output):
    # Historical Keras preprocessing used by the authors' command-line example.
    shifted = output + (-output.amin((1, 2, 3), keepdim=True)).clamp_min(0)
    scaled = shifted / shifted.amax((1, 2, 3), keepdim=True).clamp_min(1e-12)
    return (255 * scaled).floor() / 255


def load_jcd(device):
    source = HERE / "RSCD/packages_from_deepunrollnet"
    for path in (HERE / "jcd-build/warp", HERE / "jcd-build/correlation", HERE / "jcd-build/deform",
                 source / "package_forward_warp", source / "package_correlation", source / "package_core"):
        add_path(path)
    import sharpstep_detectron_cuda

    # Load Detectron2's original deformable-convolution wrapper and CUDA forward.
    detectron = ModuleType("detectron2")
    detectron.__path__ = [str(HERE / "detectron2/detectron2")]
    detectron._C = sharpstep_detectron_cuda
    layers = ModuleType("detectron2.layers")
    layers.__path__ = [str(HERE / "detectron2/detectron2/layers")]
    sys.modules["detectron2"] = detectron
    sys.modules["detectron2.layers"] = layers
    from detectron2.layers.deform_conv import DeformConv, ModulatedDeformConv
    layers.DeformConv, layers.ModulatedDeformConv = DeformConv, ModulatedDeformConv

    from RSCD.model.JCD import Model
    checkpoint = torch.load(HERE / "RSCD/checkpoints/JCD_BS-RSCD.tar", map_location="cpu", weights_only=True)
    model = Model().to(device).eval()
    model.load_state_dict({key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()})
    return model


def jcd_input(frames, variant):
    from RSCD.data.distortion_prior import distortion_map

    # Their loader uses OpenCV BGR, followed by a normalized scan-time channel.
    bgr = frames[:, 1:, [2, 1, 0]]
    height, width = frames.shape[-2:]
    prior = distortion_map(height, width, (height - 1) / 2).to(frames.device)
    if variant == "blur_only":
        prior.zero_()
    prior = prior[None, None, None].expand(len(frames), 3, 1, height, width)
    return torch.cat((bgr, prior), dim=2)
