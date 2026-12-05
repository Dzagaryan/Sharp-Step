"""Independent end-to-end verification on prerecorded paced exposures; no physics or live run."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
STAND = RUNS.parent
for name in (
    "north-star-absolute-shutter-dev-v1",
    "north-star-command-live-dev-v1",
    "north-star-visual-stop-mixture-v1",
    "north-star-visual-stop-dev-v1",
    "north-star-turn-stop-native-v1",
    "north-star-window-policy-v1",
):
    sys.path.insert(0, str(RUNS / name))
sys.path[:0] = [str(STAND / "control_gs"), str(STAND)]
import audit_native as historic
import scene_v2
from heads import LiveHead
from servo_motion import ServoMotion, OFFSETS
from optical import LampWorld, to_uint8
from mixture import MixtureDetector
from validate_clearance import intersect_segments
from validate_floor_origin import certified_snapshot
from window_schedule import absolute
from native import sha

D = json.loads((ROOT / "design.json").read_text())
ABS = RUNS / "north-star-absolute-shutter-dev-v1"
FR = np.arange(102)
CENTER = (FR + 0.5) / 30
MID = (np.arange(24) + 0.5) / 24 - 0.5
NOM = 1.913800640424501
PARAMS = ["imu", "joints", "contacts_n", "joint_target_rad", "foot_position_b_m"]
read = lambda path: json.loads(path.read_text())
near = lambda a, b, tol=1e-8: np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def calibrate():
    groups = [read(p) for p in sorted((ABS / "train-pairs").glob("*.json"))]
    rows = sum(groups, [])
    assert (
        len(groups) == 40 and len(rows) == 160 and len({r["seed"] for r in rows}) == 40
    )
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    x = np.array([r["score"] for r in rows])
    p = np.array([[r["psnr"]["2"], r["psnr"]["8"]] for r in rows])
    u = np.unique(x)
    cuts = np.r_[
        np.nextafter(u.min(), -np.inf),
        (u[1:] + u[:-1]) / 2,
        np.nextafter(u.max(), np.inf),
    ]
    gains = np.stack([np.where(x >= c, p[:, 0], p[:, 1]) for c in cuts]).mean(axis=1)
    selected = cuts[gains == gains.max()][-1]
    doc = read(ABS / "threshold.json")
    assert (
        selected == doc["threshold_px"] == NOM and doc["paired_training_sha"] == digest
    )
    return dict(
        fit_cut_px=float(selected), training_routes=40, training_windows=160, sha=digest
    )


def independent_noise(linear, seed, index, ms):
    n = float(1000 * ms / 8)
    result = np.empty((216, 384, 3), "u1")
    for j in range(6):
        sl = slice(36 * j, 36 * (j + 1))
        seedbase = [289612, seed, index, 1000, ms, j]
        read_noise = np.random.default_rng(
            np.random.SeedSequence(seedbase + [0])
        ).normal(0, 3, (36, 384, 3))
        shots = np.random.default_rng(np.random.SeedSequence(seedbase + [1])).poisson(
            n * linear[sl]
        )
        result[sl] = np.rint(np.clip((shots + read_noise) / n, 0, 1) * 255).astype("u1")
    return result


def proxy(pose):
    y, x = np.mgrid[0:5, 0:9]
    xx = 16 + (367 - 16) * x / 8
    yy = 8 + (207 - 8) * y / 4
    pts = np.stack(
        [np.ones(x.size), (191.5 - xx.ravel()) / 276, (107.5 - yy.ravel()) / 276],
        axis=1,
    )
    pv = np.array(
        [np.interp(np.linspace(-0.004, 0.004, 5), OFFSETS, k) for k in pose.T]
    ).T
    local = (pts[None] - pv[:, None, :3]) @ Rotation.from_rotvec(pv[:, 3:]).as_matrix()
    pix = -276 * local[:, :, 1:] / local[:, :, :1]
    return float(
        np.median(np.linalg.norm(pix[None] - pix[:, None], axis=-1).max(axis=(0, 1)))
    )


def geometry(case, t, cp, cq):
    scene = {k["name"]: k for k in scene_v2.solids()}
    for obj in scene.values():
        assert not intersect_segments(
            cp, np.array(obj["min_m"]) - 0.01, np.array(obj["max_m"]) + 0.01
        ).any(), obj["name"]
    assert (
        (cp > np.array(scene_v2.SPEC["bounds_min_m"]) + 0.01)
        & (cp < np.array(scene_v2.SPEC["bounds_max_m"]) - 0.01)
    ).all()
    snapshots = read(case / "physics-colliders.json")["snapshots"]
    assert len(snapshots) == 2
    errors = []
    world = 0
    inside = 0
    ocl = 0
    for shot in snapshots:
        assert certified_snapshot(scene_v2, shot)
        i = round(shot["native_s"] * 200)
        near(cp[i], shot["camera_position_m"], 2e-7)
        near(cq[i], shot["camera_orientation_wxyz"], 2e-7)
        world += len(shot["rays"])
        for ray in shot["rays"]:
            if ray["name"] == "flat_terrain" and "/Robot/" in ray["hit_path"]:
                ocl += 1
                inside += int(ray["distance_m"] == 0)
        for ray in shot["image_rays"]:
            errors.append(
                historic.rays.optical_hit(
                    scene, ray, Rotation.from_quat(cq[i][[1, 2, 3, 0]])
                )
            )
    assert len(errors) == 10 and world == 24
    return dict(
        world=world,
        camera=len(errors),
        max_cam_error_m=max(errors),
        occluded=ocl,
        origin_inside=inside,
    )


def motor(case, ctrl, bus, arm, spec, branch, first, rows):
    with (
        np.load(case / "actual-actions.npz") as a,
        np.load(case / "physics/trajectory.npz") as f,
    ):
        at, ah, act, jt, body, cause = [
            a[k]
            for k in (
                "applied_s",
                "applied_host_monotonic_s",
                "raw_actor_12",
                "processed_joint_targets_12",
                "command_body_3",
                "frame_id",
            )
        ]
        assert len(at) == 174 and np.all(np.diff(ah) > 0)
        idx = np.searchsorted(f["body_command_policy_use_s"], at - 1e-8)
        stamps = f["time_s"]
        near(body, f["body_command_m_s_rad_s"][0, idx], 1e-7)
        near(jt, f["joint_target_issued_rad"][0, idx], 2e-7)
        near(
            jt,
            f["joint_target_rad"][0, np.searchsorted(stamps, at + 0.005 - 1e-8)],
            2e-7,
        )
        near(
            jt,
            0.25 * act
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], "f4"
            ),
            2e-7,
        )
        written = ctrl["actual_stop_write"]
        assert (written["frame_id"] if written else None) == first
        if written:
            k = round(written["native_s"] * 50)
            near(written["host_monotonic_s"], ah[k])
            assert (
                cause[k] == first
                and sha(act[k]) == written["actor_sha256"]
                and sha(jt[k]) == written["joint_sha256"]
            )
        else:
            k = len(at)
        near(body[:k, 0], spec["speed"], 1e-7)
        near(body[k:, 0], 0.0, 1e-7)
        yaw = np.where(
            (at >= 1.20 - 1e-9) & (at < 1.80 - 1e-9) & (np.arange(len(at)) < k),
            D["branches"][branch],
            0.0,
        )
        near(body[:, 2], yaw, 1e-7)
        for i, r in enumerate(rows):
            if r["ack_wall_s"] is None:
                continue
            j = round(r["ack_native_s"] * 50)
            near(r["ack_wall_s"], ah[j])
            assert r["ack_actor_sha256"] == sha(act[j])
            assert r["first_stop_action"] == (first == i)
        for r in bus["events"]:
            if r["kind"] == "motor_written":
                j = round(r["sim_s"] * 50)
                assert r["actor_sha256"] == sha(act[j]) and r["joint_sha256"] == sha(
                    jt[j]
                )
                near(r["actual_body"], body[j])
                near(r["host_monotonic_s"], ah[j])
        return dict(
            count=len(at),
            first_stop_tick=None if written is None else k,
            actor_prefix_to_1p8=sha(act[at < 1.80 - 1e-9]),
            body_prefix_to_1p8=sha(body[at < 1.80 - 1e-9]),
        )


def channel(bus, arm, branch):
    assert set(bus["roles"]) == ({"motor", "observer"} if arm == "C" else {"motor"})
    (issued,) = [r for r in bus["events"] if r["kind"] == "issued"]
    (motor_,) = [r for r in bus["events"] if r["kind"] == "motor_received"]
    obs = [r for r in bus["events"] if r["kind"] == "observer_received"]
    assert len(obs) == int(arm == "C")
    packet = issued["packet"]
    assert packet["yaw_rad_s"] == D["branches"][branch]
    near(
        [packet["issued_sim_s"], packet["apply_sim_s"], packet["end_sim_s"]],
        [1.14, 1.20, 1.80],
    )
    msg = hashlib.sha256(
        json.dumps(packet, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    near([issued["sim_s"], motor_["sim_s"]], [1.14, 1.14])
    for r in [issued, motor_, *obs]:
        assert r["wire_sha256"] == msg and r["packet"] == packet
        assert r["host_monotonic_s"] >= issued["host_monotonic_s"]
    if obs:
        assert 1.14 - 1e-9 <= obs[0]["sim_s"] < 1.15 - 1e-9
    return obs[0] if obs else None


def case_audit(assignment):
    cv2.setNumThreads(1)
    route, branch, arm, stim = assignment
    spec = next(s for s in D["clips"] if s["clip_id"] == route)
    case = ROOT / "cases" / "-".join(assignment)
    vis = case / "vision"
    cam = read(vis / "camera.json")
    ctrl = read(case / "controller.json")
    bus = read(case / "bus.json")
    identity = read(case / "identity.json")
    assert [identity[k] for k in ("route", "branch", "arm", "stimulus")] == assignment
    assert (
        cam["arm"] == ctrl["arm"] == arm
        and cam["material"] == ctrl["material"] == stim
        and cam["seed"] == spec["scene_seed"]
    )
    seen = channel(bus, arm, branch)
    rows = cam["frames"]
    assert len(rows) == 102
    with (
        np.load(case / "physics/trajectory.npz") as f,
        np.load(case / "body-truth.npz") as b,
        np.load(case / "wall-clock.npz") as wc,
        np.load(vis / "camera.npz") as rgb,
        np.load(vis / "motor-rgb.npz") as motor_rgb,
        np.load(vis / "centers.npz") as cs,
    ):
        t = f["time_s"]
        xyz = b["root_pos_w"]
        quat = b["root_quat_wxyz"]
        cp = f["camera_position_m"][0]
        cq = f["camera_orientation_wxyz"][0]
        assert len(t) == 697
        near(t, b["time_s"])
        near(t, wc["native_time_s"])
        host = wc["observed_host_monotonic_s"]
        assert (np.diff(host) > 0).all()
        rot = Rotation.from_quat(cq[:, [1, 2, 3, 0]])
        rot_interp = Slerp(t, rot)
        near(cp, xyz + rot.apply(D["camera_offset_m"]), 2e-6)
        near(cq, quat, 2e-6)
        near(
            cs["position_m"],
            np.stack([np.interp(CENTER, t, v) for v in cp.T], axis=1),
            2e-7,
        )
        near(cs["rotation"], rot_interp(CENTER).as_matrix(), 2e-7)
        geo = geometry(case, t, cp, cq)
        raw, enh, delivered = (
            rgb["raw_rgb"],
            rgb["enhanced_rgb"],
            motor_rgb["enhanced_rgb"],
        )
        ids = motor_rgb["frame_id"]
        assert raw.shape == enh.shape == (102, 216, 384, 3)
        ack_ids = [i for i, r in enumerate(rows) if r["ack_wall_s"] is not None]
        assert ids.tolist() == ack_ids
        polls = read(vis / "poll-events.json")["ticks"]
        assert len(polls) == 175 and not polls[-1]["consumed_ids"]
        near([p["native_s"] for p in polls], np.arange(175) / 50)
        assert [i for p in polls for i in p["consumed_ids"]] == ack_ids
        for p in polls:
            assert p["enter_wall_s"] <= p["exit_wall_s"]
            for i in p["consumed_ids"]:
                r = rows[i]
                near(r["poll_enter_wall_s"], p["enter_wall_s"])
                near(r["poll_exit_wall_s"], p["exit_wall_s"])
                near(r["ack_native_s"], p["native_s"])
        for arr, i in zip(delivered, ids, strict=True):
            assert (
                np.array_equal(arr, enh[i])
                and sha(arr) == rows[i]["consumer_rgb_sha256"]
            )
        source = read(vis / "optical-ingress.json")
        assert source["arm"] == "S" and set(source["signals"]) == {
            "imu",
            "joint",
            "stance",
        }
        other = {k: f[k][0] for k in PARAMS}
        for k, s, step, delay in [
            ("imu", "imu", 20, 0.020),
            ("joint", "joints", 4, 0.020),
            ("stance", "contacts_n", 2, 0.005),
        ]:
            chan = source["signals"][k]
            near(chan["t"], t[::step])
            near(chan["arrived"], t[::step] + delay)
            assert chan["sha256"] == sha(other[s][::step].astype("f4"))
        imu, js, force = other["imu"], other["joints"], other["contacts_n"]
        detector = MixtureDetector()
        first = None
        hashes = []
        cold = []
        overrides = []
        false = []
        exposures = []
        clock_exceptions = []
        with tempfile.TemporaryDirectory() as out:
            head = LiveHead(
                out,
                spec["scene_seed"],
                "sensor",
                102,
                capture="motion_s",
                restoration="photon_s",
                light=1000,
                subframes=24,
                trace_only=True,
            )
            if arm.startswith("R"):
                head.kind = "photon_raw"
                head.restoration = "raw"
            sensor = ServoMotion()
            sensor.channels = head.motion.channels

            def choose(lock):
                i = len(head.plan)
                c = CENTER[i]
                policy = {"C": "C_active", "R2": "F2", "R8": "F8"}.get(arm, arm)
                prep = cam["preparations"][str(i)]
                a = prep["candidate"]
                independent_lock = np.floor((c - 0.020) * 200 + 1e-8) / 200
                near(lock, independent_lock)
                near(lock, a["cutoff_s"])
                near(lock, prep["native_lock_s"])
                if policy in ["F2", "F8"]:
                    ms = int(policy[-1])
                    assert (
                        a["score_px"] is None
                        and not a["receipt_seen"]
                        and a["sensor_ready"] is None
                        and not a["plan_active"]
                    )
                    label = "fixed"
                else:
                    score = proxy(sensor.predict(c, independent_lock, "S_joint"))
                    near(score, a["score_px"], 1e-7)
                    avail = bool(sensor.last_valid)
                    arrived = bool(seen and seen["sim_s"] <= lock + 1e-10)
                    active = bool(
                        arrived
                        and seen["packet"]["yaw_rad_s"] != 0
                        and seen["packet"]["apply_sim_s"]
                        <= c
                        < seen["packet"]["end_sim_s"]
                    )
                    sensor_short = bool(avail and score >= NOM)
                    assert [
                        a["sensor_ready"],
                        a["receipt_seen"],
                        a["plan_active"],
                        a["sensor_short"],
                        a["plan_override"],
                    ] == [
                        avail,
                        arrived,
                        active,
                        sensor_short,
                        active and not sensor_short,
                    ]
                    if active and not sensor_short:
                        overrides.append(i)
                    if arrived:
                        assert seen["host_monotonic_s"] <= prep["host_prepare_s"]
                    if not avail:
                        cold.append(i)
                    ms = 2 if active or sensor_short else 8
                    label = "startup-fixed" if not avail else policy
                assert ms == a["ms"] == prep["ms"] and label == prep["selection"]
                return ms, label

            head.choose = choose
            for k, tm in enumerate(t):
                head.telemetry(
                    tm, imu[k, :3], imu[k, 3:], js[k, :12], js[k, 12:], force[k]
                )
                old = len(head.plan)
                head.prepare_exposures(tm)
                for i in range(old, len(head.plan)):
                    r = rows[i]
                    prep = cam["preparations"][str(i)]
                    ms = prep["ms"]
                    c = CENTER[i]
                    s = c + MID * (ms / 1000)
                    assert (
                        r["frame_id"] == i
                        and head.plan[i]["exposure_ms"] == r["exposure_ms"] == ms
                    )
                    near(
                        [
                            r["center_s"],
                            r["open_s"],
                            r["close_s"],
                            prep["native_called_s"],
                        ],
                        [c, c - ms / 2000, c + ms / 2000, tm],
                    )
                    assert tm < r["open_s"] and len(s) == 24
                    first_possible = t[np.searchsorted(t, r["close_s"] - 1e-9)]
                    near(r["complete_native_s"], first_possible)
                    timing = prep["host_maps_ready_s"] < np.interp(r["open_s"], t, host)
                    if not timing:
                        clock_exceptions.append(i)
                    assert (
                        prep["host_prepare_s"]
                        <= prep["host_maps_ready_s"]
                        <= r["linear_ready_wall_monotonic_s"]
                    )
                    post = head.restored_image(
                        dict(index=i, center=c, raw=raw[i], cutoff=c + ms / 2000), None
                    )
                    assert np.array_equal(post, enh[i]), ("restoration", i)
                    assert (
                        sha(raw[i]) == r["raw_sha"] and sha(enh[i]) == r["enhanced_sha"]
                    )
                    judgment = detector(enh[i])
                    assert all(judgment[k] == r[k] for k in judgment)
                    if judgment["decision"] == "stop":
                        if first is None:
                            first = i
                        if stim == "go" or not np.any(s >= spec["signal_s"]):
                            false.append(i)
                    assert r["sealed"] and r["payload_bytes"] == enh[i].nbytes
                    assert (
                        r["raw_ready_wall_monotonic_s"]
                        <= r["enhanced_ready_wall_monotonic_s"]
                        <= r["decision_wall_monotonic_s"]
                        <= r["payload_ready_wall_s"]
                        <= r["publish_before_wall_s"]
                        <= r["publish_after_wall_s"]
                        <= r["audit_start_wall_s"]
                        <= r["audit_end_wall_s"]
                    )
                    assert r["publish_before_wall_s"] <= r["first_delivered_wall_s"]
                    if i in ack_ids:
                        assert (
                            r["first_delivered_wall_s"]
                            <= r["poll_wall_s"]
                            <= r["poll_exit_wall_s"]
                            <= r["ack_wall_s"]
                            <= r["motor_copy_begin_wall_s"]
                            <= r["motor_copy_end_wall_s"]
                        )
                    exposures.append(ms)
                    hashes.append((i, r["raw_sha"], r["enhanced_sha"]))
        assert (
            len(exposures) == 102
            and ((first is not None) == (stim == "stop"))
            and not false
        )
        motors = motor(case, ctrl, bus, arm, spec, branch, first, rows)
        preprofiles = {}
        for name, cut in [("pre_lock", 1.195), ("pre_signal", spec["signal_s"])]:
            take = t <= cut + 1e-10
            preprofiles[name] = [
                sha(q[take])
                for q in (
                    xyz,
                    quat,
                    imu,
                    js,
                    force,
                    other["foot_position_b_m"],
                    other["joint_target_rad"],
                )
            ]
        return dict(
            name=case.name,
            identity=assignment,
            geo=geo,
            motor=motors,
            frame_ids=102,
            acks=len(ack_ids),
            receipt_sim_s=seen["sim_s"] if seen else None,
            sensor_commit=cam["preparations"]["36"]["native_lock_s"],
            exps=exposures,
            world=spec["scene_seed"],
            material=stim,
            signal=spec["signal_s"],
            cold=cold,
            overrides=overrides,
            profiles=preprofiles,
            late_mapped_host_frames=clock_exceptions,
            first_stop=first,
            exact_restored=102,
            exact_detector=102,
        )


def optical_group(args):
    route, all_frames = args
    cv2.setNumThreads(1)
    spec = next(s for s in D["clips"] if s["clip_id"] == route)
    cache = {}
    result = {}
    for assignment in D["order"]:
        if assignment[0] != route:
            continue
        label = "-".join(assignment)
        case = ROOT / "cases" / label
        material = assignment[3]
        try:
            rows = read(case / "vision/camera.json")["frames"]
            world = LampWorld(spec["scene_seed"], material, spec["signal_s"])
            with np.load(case / "physics/trajectory.npz") as f:
                t = f["time_s"]
                pos = f["camera_position_m"][0]
                q = f["camera_orientation_wxyz"][0]
            rot = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))
            probes = {}
            local_n = 0
            physical = 0
            for i in range(102) if all_frames else (36, 47, 55):
                r = rows[i]
                ms = r["exposure_ms"]
                c = CENTER[i]
                times = c + MID * (ms / 1000)
                xyz = np.stack([np.interp(times, t, v) for v in pos.T], axis=1)
                rr = rot(times).as_matrix()
                flags = np.array(
                    [material == "stop" and a >= spec["signal_s"] for a in times]
                )
                key = (i, ms, sha(xyz), sha(rr), sha(flags))
                if key not in cache:
                    lin, red, area = world.acquire(times, xyz, rr)
                    assert np.array_equal(red, flags)
                    clean = sha(to_uint8(lin))
                    ra = sha(independent_noise(lin, spec["scene_seed"], i, ms))
                    cache[key] = (clean, ra, min(area))
                    local_n += 1
                clean, raw, area = cache[key]
                assert clean == r["clean_sha"] and raw == r["raw_sha"], (
                    "24-sample reintegration/shot noise",
                    i,
                    ms,
                )
                physical += 1
                if i in (36, 47, 55):
                    probes[str(i)] = dict(
                        ms=ms,
                        n_stop_samples=int(flags.sum()),
                        min_panel_pixels=area,
                        clean_sha=clean,
                        raw_sha=raw,
                    )
            result[label] = dict(
                checked=physical, independent_integrations=local_n, probes=probes
            )
        except Exception as e:
            result[label] = dict(error=repr(e))
    return result


def safe_case(args):
    try:
        return case_audit(args)
    except Exception as e:
        import traceback

        return dict(name="-".join(args), error=repr(e), trace=traceback.format_exc())


def write(path, out):
    path.write_text(
        json.dumps(
            out,
            indent=2,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        )
        + "\n"
    )


def main():
    assert os.sched_getaffinity(0) <= {30, 31}
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "independent-freeze.sha256"],
        cwd=ROOT,
        check=True,
    )
    assert len(D["order"]) == 60 and all(
        any(
            (ROOT / "cases" / "-".join(a) / m).exists()
            for m in ("finished.txt", "failed.txt")
        )
        for a in D["order"]
    )
    calibration = calibrate()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(safe_case, D["order"]))
        probes = {}
        for r in pool.map(optical_group, [(s["clip_id"], False) for s in D["clips"]]):
            probes.update(r)
    cases = {r["name"]: r for r in results}
    bad = {k: r.get("error") for k, r in cases.items() if "error" in r}
    pre = {}
    pre_all = True
    for s in D["clips"]:
        route = s["clip_id"]
        family = [
            r for r in results if r["name"].startswith(route) and "error" not in r
        ]
        common = (
            len(family) == 20
            and len({tuple(r["profiles"]["pre_lock"]) for r in family}) == 1
        )
        grouped = {}
        for branch in D["branches"]:
            zz = [r for r in family if r["identity"][1] == branch]
            expected = 8 if branch == "straight" else 6
            grouped[branch] = bool(
                len(zz) == expected
                and len({tuple(r["profiles"]["pre_signal"]) for r in zz}) == 1
            )
        pre[route] = dict(pre_lock=common, pre_signal=grouped)
        pre_all = pre_all and common and all(grouped.values())
    good = [r for r in results if "error" not in r]
    late = {
        r["name"]: r["late_mapped_host_frames"]
        for r in good
        if r["late_mapped_host_frames"]
    }
    support = sum(p.get("checked", 0) for p in probes.values())
    report = dict(
        assigned=60,
        verified=len(good),
        failures=bad,
        gt_probe_exposures=support,
        calibration=calibration,
        prefix_checks=pre,
        geometrically_valid_rays=dict(
            world=sum(r["geo"]["world"] for r in good),
            camera=sum(r["geo"]["camera"] for r in good),
            max_cam_error_m=max(
                (r["geo"]["max_cam_error_m"] for r in good), default=None
            ),
        ),
        all_acknowledged=sum(r["acks"] for r in good),
        all_checked_frames=sum(r["frame_ids"] for r in good),
        all_motor_callbacks=sum(r["motor"]["count"] for r in good),
        prepare_finished_after_observed_open=late,
        primary_pass=(not bad and pre_all and support == 180 and not late),
        cases=cases,
        probes=probes,
    )
    write(ROOT / "independent-audit.json", report)
    print("control/probes", len(good), support, "bad", bad, "late", late, flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        allopt = {}
        for r in pool.map(optical_group, [(s["clip_id"], True) for s in D["clips"]]):
            allopt.update(r)
    write(ROOT / "independent-optics-102.json", allopt)
    print(
        "full integration",
        sum(r.get("checked", 0) for r in allopt.values()),
        {k: r["error"] for k, r in allopt.items() if "error" in r},
        flush=True,
    )


if __name__ == "__main__":
    main()
