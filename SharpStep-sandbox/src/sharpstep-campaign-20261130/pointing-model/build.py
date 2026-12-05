"""Replay accepted observations and independently render the target at each actuator write."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from model import observe, features

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"closed-loop-pointing"
sys.path.insert(0, str(HERE.parent/"target-at-tick"))
from replay import detect, Renderer


def route(job):
    spec, arm = job
    rid = spec["clip_id"]
    dest = HERE/"development"/arm/(rid+".npz")
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    folder = PARENT/"runs"/rid/arm
    with np.load(folder/"physics/trajectory.npz") as z:
        t = z["time_s"]
        gyro = z["imu"][0, :, :3]
        p = z["camera_position_m"][0]
        q = z["camera_orientation_wxyz"][0]
    motion = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))
    with np.load(folder/"vision/frames.npz") as z:
        imgs = z["output"]
        cam = Renderer.from_pose(z["origin"][0], z["rotation"][0], spec["scene_seed"], True)
    ob = [observe(rgb) for rgb in imgs]
    for rgb, v in zip(imgs, ob):
        ref = detect(rgb)
        if ref is None:
            assert v is None
        else:
            np.testing.assert_array_equal(ref, v[0])
    writes = json.loads((folder/"vision/pointing.json").read_text())["writes"]
    old_scores = {r["tick"]: r for r in json.loads((folder/"metrics.json").read_text())["ticks"]}
    histories, xv, xg, act, truth, base, last, ids = [], [], [], [], [], [], [], []
    for row in writes:
        at = row["apply_s"]
        k = round(at*50)
        if k not in old_scores:
            continue
        i = row["frame"]
        if i is None:
            raise ValueError("Revisit missing-data handling before fitting")
        if not histories or histories[-1][0] != (i+.5)/30:
            histories.append(((i+.5)/30, ob[i]))
        eligible = t <= row["latest_gyro_s"]+1e-12
        v, _ = features(histories, at, None, None, "visual")
        g, pred = features(histories, at, t[eligible], gyro[eligible], "gyro")
        x = np.array([np.interp(at, t, a) for a in p.T])
        cam.paint(x, motion(at).as_matrix())
        target = np.nonzero(cam.ids==3)[1].mean()
        np.testing.assert_allclose(min(32., abs(target-row["u"])/2), old_scores[k]["px192"], atol=1e-6, rtol=0)
        key = arm if arm!="hold" else None
        ref = ob[i][0][0] if key is None else pred[key]
        np.testing.assert_allclose(ref, row["u"], atol=2e-4, rtol=0)
        xv.append(v); xg.append(g); truth.append(target); last.append(ob[i][0][0])
        base.append([pred[k] for k in ("visual", "fit3", "fit5", "quadratic3", "quadratic5", "gyro_visual")])
        act.append(at); ids.append(i)
    assert len(act)==59
    np.savez_compressed(dest, visual=xv, gyro=xg, truth=truth, last=last, analytic=base, ticks=act, ids=ids)
    return rid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("hold", "visual", "gyro_visual"), default="hold")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    specs = json.loads((PARENT/"design.json").read_text())["clips"]
    if args.check:
        specs = specs[:2]
    with ProcessPoolExecutor(5) as pool:
        for name in pool.map(route, [(s, args.arm) for s in specs]):
            print(name, flush=True)
