"""Save independent byte comparisons for two diagnosed frames in the actual failed maneuver."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from shared import ROOT, LIVE, OFF, read, write, acquire, sha, LampWorld

spec = read(LIVE / "design.json")["clips"][1]
out = {}
for arm in ("F2", "F8", "R2", "R8", "S", "C"):
    case = LIVE / "cases" / ("window-02-right-" + arm + "-stop")
    vis = case / "vision"
    with (
        np.load(case / "physics/trajectory.npz") as z,
        np.load(vis / "camera.npz") as im,
    ):
        t = z["time_s"]
        xyz = z["camera_position_m"][0]
        slerp = Slerp(
            t, Rotation.from_quat(z["camera_orientation_wxyz"][0][:, [1, 2, 3, 0]])
        )
        recorded = im["raw_rgb"]
    frames = read(vis / "camera.json")["frames"]
    world = LampWorld(spec["scene_seed"], "go", spec["signal_s"])
    for i in (55, 58):
        ms = frames[i]["exposure_ms"]
        times = frames[i]["center_s"] + OFF * ms / 1000
        p = np.stack([np.interp(times, t, v) for v in xyz.T], axis=1)
        green = acquire(
            world, spec["scene_seed"], i, ms, times, p, slerp(times).as_matrix()
        )
        actual = recorded[i]
        diff = np.any(actual != green, axis=2)
        out[f"{arm}/{i}"] = dict(
            ms=ms,
            original_raw_sha=sha(actual),
            matched_go_sha=sha(green),
            different_rgb_pixels=int(diff.sum()),
        )
        assert (not diff.any()) == (i == 58)
write(ROOT / "witness.json", out)
