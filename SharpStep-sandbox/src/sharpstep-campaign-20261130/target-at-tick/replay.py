"""Replay timestamped directions to the motor-rate consumer on common prerecorded inputs."""
from functools import partial
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
OLD = HERE.parent.parent / "sharpstep-campaign-20261128"
sys.path.insert(0, str(OLD / "compact-live"))
from measure import filter_rgb
from visual_servo import ServoVision
from render import Renderer, FX, CX, CY

cv2.setNumThreads(1)
MODES = ("hold", "visual", "gyro", "gyro_visual", "reversed", "late", "sharp_hold")


def read(path):
    return json.loads(path.read_text())


def detect(rgb):
    r, g, b = cv2.split(rgb)
    mask = np.asarray((r >= 90) & (cv2.subtract(r, g) >= 36) & (cv2.subtract(g, b) >= 25), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, sizes, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = 1 + np.argmax(sizes[1:, cv2.CC_STAT_AREA]) if count > 1 else None
    point = centers[best] if best is not None and sizes[best, cv2.CC_STAT_AREA] >= 80 else None
    old_result = ServoVision.find_box(rgb)
    assert (point is None and old_result is None) or (point is not None and abs(point[0] - old_result) < 1e-9)
    return point


def warp(uv, start, stop, times, rates, sign=1.):
    """Camera forward-left-up bearing to fixed scene point, transported by measured rotations."""
    if not len(times) or times[0] > start or stop <= start:
        return uv.copy()
    inner = times[(times > start) & (times < stop)]
    knots = np.r_[start, inner, stop]
    idx = np.searchsorted(times, knots[:-1], side="right") - 1
    used = Rotation.from_rotvec(-sign * rates[idx] * np.diff(knots)[:, None])
    ray = np.array([1., (CX - uv[0])/FX, (CY - uv[1])/FX])
    for step in used:
        ray = step.apply(ray)
    return np.array([CX, CY]) - FX * ray[1:] / ray[0]


def locate(point, now, prior, previous, transport, delayed):
    t, uv = point
    gyro = transport(uv, t, now)
    res = {"hold": uv, "gyro": gyro, "reversed": transport(uv, t, now, -1), "late": delayed(uv, t, now)}
    if previous is None:
        res.update(visual=uv, gyro_visual=gyro)
    else:
        scale = (now - t) / (t - prior)
        res["visual"] = uv + scale * (uv - previous)
        res["gyro_visual"] = gyro + scale * (uv - transport(previous, prior, t))
    return res


def yaw(u):
    return np.clip(-2.4 * (u-250.)/FX, -.7, .7)


def work(spec):
    route = spec["clip_id"]
    source = OLD / "compact-live/runs" / route / "Photon"
    log = OLD / "compact-live/specialist-host/runs/Revise" / route / "Photon"
    act, sink = read(log / "actor.json"), read(log / "sink.json")
    with np.load(source / "physics/trajectory.npz") as x:
        ts = x["time_s"].astype(float)
        xyz = x["camera_position_m"][0]
        quat = x["camera_orientation_wxyz"][0]
    with np.load(source / "vision/frames.npz") as f:
        raw, centers, locations, orientations = (f[k] for k in ("raw", "box_center_x", "origin", "rotation"))
    slerp = Slerp(ts, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))
    cam = Renderer.from_pose(locations[0], orientations[0], spec["scene_seed"], True)
    def truth(t):
        pose = np.array([np.interp(t, ts, v) for v in xyz.T])
        cam.paint(pose, slerp(t).as_matrix())
        y, x = np.nonzero(cam.ids == 3)
        if not len(x):
            return None
        return np.array([x.mean(), y.mean()])
    ft = (np.arange(len(raw))+.5)/30
    calibrated = np.array([truth(t) for t in ft])
    np.testing.assert_allclose(calibrated[:, 0], centers, rtol=0, atol=1e-10)
    observed = [detect(filter_rgb(im, 1000, 20)) for im in raw]
    imut = np.array([row[0] for row in act["imu"]])
    rates = np.array([row[1] for row in act["imu"]])
    recv = np.array([row[2] for row in act["imu"]], dtype=np.int64)
    epoch = act["epoch"]
    current = previous = None
    traces = []
    for tick, frame, arm, written, received, actual_yaw in sink:
        nominal_ns = act["scheduled_ticks_ns"][tick]
        now = (nominal_ns-epoch)/1e9
        at = (received-epoch)/1e9
        target = truth(at)
        assert target is not None and written >= nominal_ns and received >= written and arm == 0
        if frame < 0:
            traces.append(dict(tick=tick, frame=frame, target_u=target[0], time_s=at,
                               absolute_yaw={k: abs(yaw(target[0])) for k in MODES}))
            continue
        if frame != current and observed[frame] is not None:
            previous, current = current, frame
        assert current is not None and np.isclose(actual_yaw,yaw(observed[current][0]),rtol=0,atol=1e-7)
        masks = [(recv+int(delay*1e9) <= nominal_ns) & (imut <= now+1e-10) for delay in (0., .040)]
        def transport(mask):
            return lambda uv, start, end, sign=1.: warp(uv, start, end, imut[mask], rates[mask], sign)
        predictions = locate((ft[current], observed[current]), now, ft[previous] if previous is not None else None,
                             observed[previous] if previous is not None else None, *map(transport, masks))
        predictions["sharp_hold"] = calibrated[current]
        traces.append(dict(tick=tick, frame=int(frame), target_u=target[0], time_s=at,
                           age_ms=1000*(at-ft[current]), since_last_packet_ms=1000*(now-imut[masks[0]][-1]),
                           estimated_u={k: float(v[0]) for k,v in predictions.items()},
                           absolute_px192={k: float(abs(v[0]-target[0])*.5) for k,v in predictions.items()},
                           absolute_yaw={k: float(abs(yaw(v[0])-yaw(target[0]))) for k,v in predictions.items()}))
    stats = {}
    for m in MODES:
        e = [t["absolute_yaw"][m] for t in traces]
        uv = [t["absolute_px192"][m] for t in traces if t["frame"] >= 0]
        stats[m] = {"yaw_all": float(np.mean(e)), "px192": float(np.mean(uv)), "p95_px192": float(np.quantile(uv,.95))}
    return dict(route=route, samples=len(traces), no_frame=sum(t["frame"]<0 for t in traces), stats=stats, ticks=traces)


def main():
    design = read(OLD / "compact-live/design.json")
    runs = list(map(work, design["clips"]))
    n = len(runs)
    samples = np.random.default_rng(360702).integers(n, size=(20000,n))
    contrasts = {}
    for name, base in [("gyro","hold"),("gyro","visual"),("gyro_visual","visual"),("gyro_visual","gyro"),
                       ("reversed","gyro"),("late","gyro"),("sharp_hold","hold")]:
        metrics = {}
        for field in ("yaw_all","px192","p95_px192"):
            gain = np.array([r["stats"][base][field] - r["stats"][name][field] for r in runs])
            metrics[field] = dict(reduction=gain.mean(), interval=np.quantile(gain[samples].mean(1),[.025,.975]).tolist(),
                                  positive=int((gain>0).sum()))
        contrasts[name+"-"+base] = metrics
    (HERE / "results.json").write_text(json.dumps(dict(routes=runs, contrasts=contrasts),indent=1,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
