"""Reconstruct the complete exposure and independent shot process on each actual trajectory."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def audit(case, row, spec, phase, evidence):
    material = row[3]
    camera = phase.read(case / "vision/camera.json")
    with np.load(case / "physics/trajectory.npz") as z:
        time = z["time_s"]
        pos = z["camera_position_m"][0]
        quat = z["camera_orientation_wxyz"][0]
    rot = Slerp(time, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))
    world = phase.LampWorld(spec["scene_seed"], material, spec["signal_s"])
    red = []
    with np.load(case / "vision/camera.npz") as z:
        raw = z["raw_rgb"]
    for i, r in enumerate(camera["frames"]):
        ms = r["exposure_ms"]
        times = r["center_s"] + phase.FRACTIONS*(ms/1000)
        positions = np.stack([np.interp(times, time, col) for col in pos.T], axis=1)
        linear, flags, area = world.acquire(times, positions, rot(times).as_matrix())
        assert digest(linear) == evidence["linear_sha256"][i], (case, i, "float64 linear")
        assert digest(phase.to_uint8(linear)) == r["clean_sha"], (case, i, "integrated image")
        restored_raw = phase.audit.independent_noise(linear, spec["scene_seed"], i, ms)
        assert np.array_equal(restored_raw, raw[i]), (case, i, "shot+read noise")
        red.append(sum(int(n) for flag, n in zip(flags, area, strict=True) if flag))
    return dict(exact_linear=len(red), exact_raw=len(red), optical_samples=len(red)*24,
                frames_with_red_photons=[i for i, n in enumerate(red) if n])
