"""Factorial exposure/decoder replay on the three archived command-driven trajectories."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.sched_setaffinity(0, {24, 25})
ROOT = Path(__file__).resolve().parent
STAND = ROOT.parents[1]
OLD = ROOT.parent / "north-star-sustained-live-v1"
WALL = ROOT.parent / "north-star-wall-clock-v1"
sys.path[:0] = [str(STAND / "control_gs"), str(WALL)]
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from concurrent.futures import Future
import gather_launcher
from photon_servo import PhotonServo
from render import CX, CY, FX, Renderer, to_uint8
from score_sustained import WINDOWS, quality
from tile_noise import TileNoise

cv2.setNumThreads(1)
N = 900
METRICS = ("endpoint_px192", "retention_fraction", "psnr_db")
ARMS = ("CC", "CS", "SC", "SS")
EVAL = {i for start in WINDOWS for i in range(start, start + 12)}


def digest(array):
    return hashlib.sha256(array).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Windows:
    """Compact storage implementing precisely the two forms of slicing used by quality()."""
    def __init__(self):
        self.frames = {}

    def __getitem__(self, key):
        first, *rest = key if isinstance(key, tuple) else (key,)
        batch = np.stack([self.frames[i] for i in range(first.start, first.stop)])
        return batch[(slice(None), *rest)]


def make_maps(decoder, pose, ms):
    if not np.any(pose):
        return None
    maps = []
    for end in decoder.endpoints(pose, ms):
        rot = Rotation.from_rotvec(end[3:]).as_matrix().astype("f4")
        xyz = cv2.transform(decoder.decoder.points - end[:3].astype("f4"), rot.T)
        scale = -FX / np.maximum(xyz[:, :, 0], .1)
        u = (CX + xyz[:, :, 1] * scale).astype("f4")
        v = (CY + xyz[:, :, 2] * scale).astype("f4")
        maps.append(cv2.convertMaps(u, v, cv2.CV_16SC2))
    return maps


def restore(decoder, pose, ms, i, noisy):
    decoder.plan[i]["exposure_ms"] = ms
    decoder.maps[i] = make_maps(decoder, pose, ms)
    return decoder.restored_image({"index": i, "raw": noisy}, None)


class Optics:
    def __init__(self, view, ticks, xyz, quats, seed):
        self.view, self.ticks, self.xyz = view, ticks, xyz
        # Interpolate only the physical quaternion pairs bracketing each sub-sample.
        self.slerp = Slerp(ticks, Rotation.from_quat(quats[:, [1, 2, 3, 0]]))
        self.noise = TileNoise(seed, 1000, "serial", pin=False)
        self.view.call = gather_launcher.load()

    def acquire(self, i, ms):
        times = (i + .5) / 30 + ((np.arange(24) + .5) / 24 - .5) * (ms / 1000.)
        origins = np.stack([np.interp(times, self.ticks, v) for v in self.xyz.T], axis=-1)
        accum = np.zeros_like(self.view.linear, dtype=np.float64)
        for p, r in zip(origins, self.slerp(times).as_matrix()):
            self.view.paint(p, r)
            accum += self.view.linear
        linear = accum / 24
        # Reuse the deployed tile RNG settings without a background worker.
        future = Future()
        future.set_result(self.noise.read(i, ms))
        self.noise.pregenerated[i] = future
        noisy = self.noise.acquire(linear, i, ms)
        return digest(to_uint8(linear)), noisy


def route(clip):
    case = OLD / "cases" / f"{clip}-motion_c-photon_c"
    vis = case / "vision"
    stage = json.loads((vis / "photon-stages.json").read_text())
    log = json.loads((vis / "controller.json").read_text())
    with np.load(vis / "frames.npz") as data:
        origins, rotations = data["origin"], data["rotation"]
    with np.load(vis / "photon-rgb.npz") as data:
        raw = data["noisy_rgb"]
    with np.load(case / "physics/trajectory.npz") as data:
        ticks, xyz, quats = data["time_s"], data["camera_position_m"][0], data["camera_orientation_wxyz"][0]
        commands = {round(t * 200): k for k, t in enumerate(data["body_command_policy_use_s"]) if t >= -1e-9}
        imu, qdq, forces = data["imu"][0], data["joints"][0], data["contacts_n"][0]
        feet, body, joints = data["foot_position_b_m"][0], data["body_command_m_s_rad_s"][0], data["joint_target_issued_rad"][0]
    seed = log["seed"]
    view = Renderer.from_pose(origins[0], rotations[0], seed, True)
    optics = Optics(view, ticks, xyz, quats, seed)
    sh_actual = np.array([r["exposure_ms"] for r in log["rows"]])
    audit = []
    for ms in np.unique(sh_actual):
        selected = np.flatnonzero(sh_actual == ms)
        for i in selected[[0, len(selected)//2, -1]]:
            i = int(i)
            h, rgb = optics.acquire(i, int(ms))
            expected = stage["frames"][i]
            assert h == expected["integrated_rgb_sha256"], (clip, i, ms, "linear", h)
            assert digest(rgb) == expected["noisy_rgb_sha256"] == digest(raw[i]), (clip, i, ms, "noisy")
            audit.append(dict(frame=i, exposure_ms=int(ms), integrated_sha256=h, noisy_sha256=digest(rgb)))
    print(clip, "native rerender QA", len(audit), flush=True)
    assert all(p["selection"] != "missed-programming-fallback" for p in stage["plans"].values())
    imgs = {k: Windows() for k in (*ARMS, "raw_C", "raw_S")}
    decisions, alt_shas, retained_shas = [], {}, []
    with tempfile.TemporaryDirectory(prefix="factorial-replay-") as out:
        models = {k: PhotonServo(out, seed, "sensor", N, capture="motion_"+k.lower(),
                                 restoration="photon_"+k.lower(), light=1000) for k in ("C","S")}
        for j, t in enumerate(ticks):
            for model in models.values():
                model.telemetry(t, imu[j,:3], imu[j,3:], qdq[j,:12], qdq[j,12:], forces[j])
                model.stance(t, feet[j], forces[j])
            i = len(decisions)
            if i < N:
                center = (i+.5)/30
                lock = np.floor((center-.020)*200+1e-8)/200.
                if t >= lock-1e-8:
                    assert abs(stage["preparation"][str(i)]["called_on_tick"] - t) < 1e-10
                    choices, poses, reasons = {}, {}, {}
                    for k, model in models.items():
                        choices[k], reasons[k] = model.choose(lock)
                        poses[k] = model.motion.predict(center,lock,mode=k+"_joint")
                        model.plan[i] = {}
                    original = stage["plans"][str(i)]
                    assert choices["C"] == sh_actual[i] == original["exposure_ms"] and reasons["C"] == original["selection"]
                    decisions.append(dict(frame_id=i, lock_s=float(lock), c=int(choices["C"]), s=int(choices["S"]),
                                          reason_c=reasons["C"], reason_s=reasons["S"]))
                    assert digest(raw[i]) == stage["frames"][i]["noisy_rgb_sha256"]
                    out_cc = restore(models["C"], poses["C"], choices["C"], i, raw[i])
                    h = digest(out_cc)
                    assert h == stage["frames"][i]["enhanced_rgb_sha256"], (clip, i, "restoration")
                    retained_shas.append(h)
                    if i in EVAL:
                        imgs["raw_C"].frames[i] = raw[i]
                        imgs["CC"].frames[i] = out_cc
                        imgs["CS"].frames[i] = restore(models["S"], poses["S"], choices["C"], i, raw[i])
                        if choices["S"] == choices["C"]:
                            imgs["raw_S"].frames[i] = raw[i]
                            imgs["SC"].frames[i] = imgs["CC"].frames[i]
                            imgs["SS"].frames[i] = imgs["CS"].frames[i]
                        else:
                            linear_sha, alt = optics.acquire(i, choices["S"])
                            alt_shas[i] = dict(integrated_sha256=linear_sha, noisy_sha256=digest(alt))
                            imgs["raw_S"].frames[i] = alt
                            for k, model in models.items():
                                imgs["S"+k].frames[i] = restore(model, poses[k], choices["S"], i, alt)
            if j in commands:
                ind = commands[j]
                for model in models.values():
                    model.issued(t, body[ind], joints[ind])
    optics.noise.close()
    assert len(decisions) == N
    scored = quality(origins, rotations, log["scene"], seed, imgs)
    orig_direct = json.loads((OLD / f"{clip}-common-pixels.json").read_text())
    for arm, key in (("CC","photon_c"), ("CS","photon_s")):
        assert scored["methods"][arm] == orig_direct["scored"][key], (clip,arm,scored["methods"][arm],orig_direct["scored"][key])
    cross = {f"{a}{b}": sum(r["c"] == a and r["s"] == b for r in decisions)
             for a in (2,8) for b in (2,8)}
    scored_cross = {f"{a}{b}": sum(r["c"] == a and r["s"] == b for r in decisions if r["frame_id"] in EVAL)
                    for a in (2,8) for b in (2,8)}
    result = dict(clip=clip, scene_seed=seed, replayed_native_pose_QA=audit,
                  original_noisy_and_reconstructed_cc_sha_matched=len(retained_shas),
                  enhanced_manifest_sha256=digest("".join(retained_shas).encode()), all_capture_choices=decisions,
                  c_ms_then_s_ms_frequency=cross, scoring_frame_frequency=scored_cross,
                  changed_scored_frame_hashes=alt_shas, scores=scored,
                  native_source_sha256={k: hashlib.sha256(path.read_bytes()).hexdigest() for k,path in
                                        (("native",case/"physics/trajectory.npz"),("clocks",vis/"photon-stages.json"))})
    write(ROOT / f"{clip}.json",result)
    print(clip, "scored", scored["methods"]["CC"]["eligible"], cross, scored_cross, flush=True)


if __name__ == "__main__":
    clips = [entry["clip_id"] for entry in json.loads((OLD/"design.json").read_text())["clips"]]
    for clip in clips:
        route(clip)
