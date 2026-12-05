"""Sampling coordinates for rolling-shutter correction using row-wise relative poses."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from exposure_scene import FOCAL_PX, WIDTH


def sampling_grid(depth, row_position, row_rotation, iterations=4, stride=1):
    """Map reference pixels into the source scan.

    Depth is the forward coordinate in the reference camera's x-forward frame.
    Row poses express the source camera origin and orientation in that frame.
    Return pixel coordinates in x, y order and optical depth at those coordinates.
    """
    height, width = depth.shape
    focal = FOCAL_PX * width / WIDTH
    oy, ox = (height - 1) / 2, (width - 1) / 2
    y, x = np.meshgrid(np.arange(0, height, stride), np.arange(0, width, stride), indexing="ij")
    points = depth[::stride, ::stride, None] * np.stack(
        (np.ones_like(x), (ox - x) / focal, (oy - y) / focal), axis=-1)
    sampled_y = y
    for _ in range(iterations):
        clipped = sampled_y.clip(0, height - 1)
        lo = clipped.astype(np.intp)
        hi = np.minimum(lo + 1, height - 1)
        mix = (clipped - lo)[..., None]
        lower = np.einsum("hwi,hwij->hwj", points - row_position[lo], row_rotation[lo])
        upper = np.einsum("hwi,hwij->hwj", points - row_position[hi], row_rotation[hi])
        local = lower + mix * (upper - lower)
        with np.errstate(divide="ignore", invalid="ignore"):
            sampled_x = ox - focal * local[..., 1] / local[..., 0]
            sampled_y = oy - focal * local[..., 2] / local[..., 0]
        if not np.isfinite(sampled_y).all():
            raise ValueError("Projection crossed the camera plane")
    return np.stack((sampled_x, sampled_y), axis=-1), local[..., 0]


def relative_rows(track, center, offsets):
    """Use a camera-pose interpolation function to express a scan in its center camera."""
    reference_position, reference_rotation = track(np.asarray(center))
    position, rotation = track(center + offsets)
    axes = reference_rotation.T
    return (position - reference_position) @ reference_rotation, axes @ rotation


def expand_trajectory(offsets, translation, rotvec, row_offsets):
    """Interpolate a predicted rigid camera trajectory to each row center."""
    positions = np.stack([np.interp(row_offsets, offsets, axis) for axis in translation.T], axis=-1)
    rotations = Slerp(offsets, Rotation.from_rotvec(rotvec))(row_offsets).as_matrix()
    return positions, rotations
