"""Registered independent validation of preview ordering, sibling equality, physical outcome, and actual image use."""

import hashlib
import itertools
import importlib.util
import subprocess
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp, Slerp

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / "north-star-collider-scene-dev-v1"
sys.path[:0] = [str(V2), str(ROOT.parents[1] / "control_gs")]
import scene_v2
import score_sustained
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from render import Renderer, to_uint8, write_json
from validate_clearance import intersect_segments

sys.path.insert(0, str(ROOT.parent / "north-star-wall-clock-v1"))
from tile_noise import TileNoise

D = json.loads((ROOT / "design.json").read_text())
P = D["preview"]
ON, END = P["onset_s"], P["end_s"]
read = lambda f: json.loads(f.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def required(condition, reason):
    if not condition:
        raise ValueError(reason)


ray_spec = importlib.util.spec_from_file_location(
    "native_rays", ROOT.parent / "north-star-slot-shutter-dev-v1/score.py"
)
ray_mod = importlib.util.module_from_spec(ray_spec)
ray_spec.loader.exec_module(ray_mod)


def verify_sensor_ledger(case, f, choice):
    ledger = read(case / "sensor-packet-ledger.json")["rows"]
    t = f["time_s"]
    imu = f["imu"][0]
    joint = f["joints"][0]
    contact = f["contacts_n"][0]
    feet = f["foot_position_b_m"][0]
    signed = []
    for r in ledger:
        i = int(round(r["measured_sim_s"] * 200))
        kind = r["kind"]
        period, delay, vector = {
            "imu": (20, 0.02, imu[i]),
            "joint_encoders": (4, 0.02, np.r_[joint[i], contact[i]]),
            "stance": (2, 0.005, np.r_[feet[i].ravel(), contact[i]]),
        }[kind]
        required(
            i % period == 0
            and abs(r["measured_sim_s"] - t[i]) < 1e-7
            and abs(r["available_sim_s"] - t[i] - delay) < 1e-7,
            "sensor ingress time grid",
        )
        required(
            r["values_sha256"] == digest(np.asarray(vector, dtype="f4")),
            "sensor payload different from physical sample",
        )
        if r["available_sim_s"] <= 1.195 + 1e-10:
            signed.append(
                (kind, r["measured_sim_s"], r["available_sim_s"], r["values_sha256"])
            )
    required(
        hashlib.sha256(json.dumps(signed, separators=(",", ":")).encode()).hexdigest()
        == choice["strict_sensor_signature"]
        and len(signed) == choice["strict_sensor_packet_count"],
        "effective lock signature",
    )
    return len(signed)


def one(clip, branch):
    case = ROOT / "cases" / f"{clip}-{branch}"
    vision = case / "vision"
    spec = next(r for r in D["clips"] if r["clip_id"] == clip)
    required(
        (case / "load-after.txt").is_file()
        and not (case / "failed-exit-code.txt").exists(),
        "acquisition failed or incomplete",
    )
    meta = read(case / "physics/metadata.json")
    required(
        meta["seed"] == spec["seed"]
        and meta["initial_pose"] == spec["initial_pose"]
        and meta["clip_id"] == clip
        and not meta["reset_environments"],
        "seed, initial pose or failed native run",
    )
    v = read(case / "preview-events.json")
    rows = v["events"]
    expected = P["yaw_magnitudes_rad_s"][branch]
    packet = next(r for r in rows if r["kind"] == "issued")
    cams = next(r for r in rows if r["kind"] == "observer_received")
    mot = next(r for r in rows if r["kind"] == "motor_received")
    ch = next(r for r in rows if r["kind"] == "shutter_choice")
    required(
        packet["wire_sha256"] == cams["wire_sha256"] == mot["wire_sha256"]
        and packet["packet"]["yaw_rad_s"] == expected,
        "wire bytes/intent",
    )
    required(
        all(abs(r["sim_s"] - P["issued_s"]) < 1e-8 for r in (packet, cams, mot)),
        "native delivery clock",
    )
    required(
        packet["host_monotonic_s"] <= cams["host_monotonic_s"] <= ch["host_monotonic_s"]
        and packet["host_monotonic_s"] <= mot["host_monotonic_s"],
        "causal host clocks",
    )
    wall = read(vision / "wall-clock.json")
    st = read(vision / "photon-stages.json")
    ctr = read(vision / "controller.json")
    tick = np.array(wall["ticks"])
    stages = {r["frame_id"]: r for r in st["frames"]}
    applied = {r["frame_id"]: r for r in v["image_lateral_applied"]}
    required(
        ctr["seed"] == spec["scene_seed"]
        and len(stages) == 90
        and len(ctr["rows"]) == 90,
        "capture count/scene seed",
    )
    wire = json.dumps(packet["packet"], sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )
    required(
        hashlib.sha256(wire).hexdigest() == packet["wire_sha256"]
        and all(
            x["nbytes"] == len(wire) and x["packet"] == packet["packet"]
            for x in (packet, cams, mot)
        )
        and ch["observer_packet"] == packet["packet"],
        "actual atomic payload",
    )
    with np.load(vision / "photon-rgb.npz") as pix:
        for key, tag in (
            ("noisy_rgb", "noisy_rgb_sha256"),
            ("enhanced_rgb", "enhanced_rgb_sha256"),
        ):
            rgb = pix[key]
            required(
                rgb.shape == (90, 216, 384, 3) and rgb.dtype == np.uint8,
                "captured array specification",
            )
            required(
                all(digest(rgb[i]) == stages[i][tag] for i in range(90)),
                "captured bytes hash",
            )
    shutters = np.array([stages[i]["exposure_ms"] for i in range(90)])
    ms = 8
    required(
        shutters[36] == ms and all(shutters[i] == 8 for i in range(90) if i != 36),
        "real shutter profile",
    )
    required(
        abs(ch["sim_s"] - 1.195) < 1e-8 and ch["chosen_ms"] == ms,
        "registered first camera choice",
    )
    prep = st["preparation"]["36"]
    center = 36.5 / 30
    wall_open = wall["epoch_monotonic_s"] + np.interp(
        center - ms / 2000, tick[:, 0], tick[:, 1]
    )
    ready = prep["wall_camera_choice_ready"]
    required(
        cams["host_monotonic_s"] < ch["host_monotonic_s"] <= ready + 1e-5
        and ready < wall_open,
        "actual shutter programming deadline",
    )
    with (
        np.load(case / "physics/trajectory.npz") as f,
        np.load(vision / "all-actor-applications.npz") as a,
        np.load(vision / "frames.npz") as fr,
    ):
        t = f["time_s"]
        xyz = f["camera_position_m"][0]
        q = f["camera_orientation_wxyz"][0]
        mc = f["body_command_policy_use_s"]
        body = f["body_command_m_s_rad_s"][0]
        sample_t = a["applied_sim_s"]
        acts = a["raw_actor_12"]
        prescribed = np.where((mc >= ON - 1e-9) & (mc < END - 1e-9), expected, 0.0)
        keep = mc >= -1e-8
        np.testing.assert_allclose(body[keep, 2], prescribed[keep], rtol=0, atol=1e-6)
        reqs = np.asarray(
            [[r[0], r[1], r[2]] for r in v["motor_command_rows_t_yaw_lateral_frame"]]
        )
        # The terminal state generates one next-step request, which is never consumed.
        required(
            abs(reqs[-1, 0] - D["duration_s"]) < 1e-8
            and abs(reqs[-2, 0] - mc[-1]) < 1e-8
            and abs(reqs[-1, 0] - mc[-1] - 0.02) < 1e-8,
            "exact terminal pending request",
        )
        reqs = reqs[:-1]
        np.testing.assert_allclose(reqs[:, 0], sample_t, rtol=0, atol=1e-8)
        ix = np.searchsorted(mc, reqs[:, 0] - 1e-8)
        np.testing.assert_allclose(body[ix, 1], reqs[:, 2], rtol=0, atol=1e-7)
        np.testing.assert_allclose(body[ix, 2], reqs[:, 1], rtol=0, atol=1e-7)
        required(
            all(i >= 36 for i in applied)
            and all(r["used_s"] is None for r in ctr["rows"][:36]),
            "closed-loop visual writes before fork",
        )
        for i, r in applied.items():
            w = wall["frames"][i]
            j = np.searchsorted(sample_t, r["sim_s"] - 1e-8)
            k = np.searchsorted(mc, r["sim_s"] - 1e-8)
            required(
                abs(sample_t[j] - r["sim_s"]) < 1e-8
                and digest(acts[j]) == r["actor_sha256"],
                "actual image motor SHA",
            )
            required(
                abs(body[k, 1] - r["command_lateral_m_s"]) < 1e-7
                and abs(
                    r["command_lateral_m_s"]
                    - np.clip(
                        -(ctr["rows"][i]["target_u_px"] - 250) / 276 * 0.1, -0.08, 0.08
                    )
                )
                < 1e-8,
                "image command/body write",
            )
            required(
                abs(
                    r["host_monotonic_s"]
                    - (w["host_used_s"] + wall["epoch_monotonic_s"])
                )
                < 1e-7,
                "host timing target lateral write",
            )
        pos, rots = fr["origin"], fr["rotation"]
        required(pos.shape == (90, 3), "actual scheduled coverage")
        native_pre = t <= ON + 1e-10
        motor_pre = mc < ON - 1e-9
        signature = {
            k: digest(f[k][0, native_pre])
            for k in (
                "camera_position_m",
                "camera_orientation_wxyz",
                "imu",
                "joints",
                "contacts_n",
                "foot_position_b_m",
                "joint_target_rad",
            )
        }
        ledger_count = verify_sensor_ledger(case, f, ch)
        signature.update(
            raw_actor_prefix=digest(acts[sample_t < 1.2 - 1e-9]),
            past_executed_body=digest(body[motor_pre]),
            past_issued_joints=digest(f["joint_target_issued_rad"][0, motor_pre]),
            pure_sensor_ingress_at_lock=ch["strict_sensor_signature"],
            pre_rgb_digest=hashlib.sha256(
                "".join(
                    stages[i]["noisy_rgb_sha256"] + stages[i]["enhanced_rgb_sha256"]
                    for i in range(36)
                ).encode()
            ).hexdigest(),
        )
        rot = Rotation.from_quat(q[:, [1, 2, 3, 0]])
        yaw = np.unwrap(np.arctan2(rot.as_matrix()[:, 1, 0], rot.as_matrix()[:, 0, 0]))
        yaw_change = np.rad2deg(np.interp(END, t, yaw) - np.interp(ON, t, yaw))
        prefix_yaw_deg = np.rad2deg(np.interp(ON, t, yaw))
        span = (t >= ON - 1e-9) & (t <= END + 1e-9)
        omega = f["imu"][0, :, 2]
        bounds = {}
        for obj in scene_v2.SPEC["objects"]:
            bounds[obj["name"]] = int(
                intersect_segments(
                    xyz, np.array(obj["min_m"]) - 0.01, np.array(obj["max_m"]) + 0.01
                ).sum()
            )
        required(not any(bounds.values()), "camera center entered 1cm collider guard")
        required(len(t) == 649 and len(acts) == 162, "complete 200/50Hz sources")
        joints = f["joint_target_issued_rad"][0][ix]
        rest = np.array(
            [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
            dtype="f4",
        )
        np.testing.assert_allclose(joints, acts * 0.25 + rest, rtol=0, atol=2e-7)
        np.testing.assert_allclose(
            f["joint_target_rad"][0, np.searchsorted(t, sample_t + 0.005 - 1e-9)],
            joints,
            rtol=0,
            atol=2e-7,
        )
        center = (np.arange(90) + 0.5) / 30
        np.testing.assert_allclose(
            pos,
            np.stack([np.interp(center, t, k) for k in xyz.T], axis=-1),
            atol=2e-7,
            rtol=0,
        )
        required(
            np.max(
                (Slerp(t, rot)(center).inv() * Rotation.from_matrix(rots)).magnitude()
            )
            < 1e-6,
            "capture center native orientation",
        )
        em = {v["name"]: v for v in scene_v2.solids()}
        for name, solid in em.items():
            required(
                not any(
                    intersect_segments(
                        xyz,
                        np.array(solid["min_m"]) - 0.01,
                        np.array(solid["max_m"]) + 0.01,
                    )
                ),
                name + " margin",
            )
        lo = np.asarray(scene_v2.SPEC["bounds_min_m"])
        hi = np.asarray(scene_v2.SPEC["bounds_max_m"])
        required(((xyz > lo + 0.01) & (xyz < hi - 0.01)).all(), "room clearance")
        snapshots = read(case / "physics-colliders.json")["snapshots"]
        errors = []
        for snap in snapshots:
            ni = int(round(200 * snap["native_s"]))
            np.testing.assert_allclose(
                xyz[ni], snap["camera_position_m"], rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                q[ni], snap["camera_orientation_wxyz"], rtol=0, atol=1e-7
            )
            required(
                len(snap["usd"]) == len(em)
                and len(snap["rays"]) == 12
                and len(snap["image_rays"]) == 5,
                "all fixed and optical ray witnesses",
            )
            for obj in snap["usd"]:
                s = em[obj["name"]]
                required(
                    obj["collision_enabled"]
                    and np.max(
                        abs(
                            np.r_[obj["usd_min_m"], obj["usd_max_m"]]
                            - np.r_[s["min_m"], s["max_m"]]
                        )
                    )
                    < 0.002,
                    "USD extent and collision",
                )
            for ray in snap["rays"]:
                fp = (
                    scene_v2.prim_path(ray["name"]) + "/geometry/mesh"
                    if ray["name"] in em
                    else "/World/ground/terrain/mesh"
                )
                required(ray["hit_path"] == fp, "fixed PhysX ray first hit")
            errors.extend(
                ray_mod.optical_hit(em, ray, rot[ni]) for ray in snap["image_rays"]
            )
        required(len(errors) == 20, "optical witness count")
        required(
            ctr["subframes"] == 24 and st["light"] == 1000, "registered radiometry"
        )
        sub_times = 36.5 / 30 + ((np.arange(24) + 0.5) / 24 - 0.5) * 0.008
        pp = np.stack([np.interp(sub_times, t, col) for col in xyz.T], axis=1)
        rr = Slerp(t, rot)(sub_times).as_matrix()
        scene_v2.install_renderer()
        view = Renderer.from_pose(pos[0], rots[0], spec["scene_seed"], True)
        integral = np.zeros((216, 384, 3), dtype=np.float64)
        for origin, attitude in zip(pp, rr):
            view.paint(origin, attitude)
            integral += view.linear
        integral /= 24
        camera = TileNoise(spec["scene_seed"], 1000, "serial", pin=False)
        camera.prepare(36, 8)
        noisy = camera.acquire(integral, 36, 8)
        camera.close()
        required(
            digest(to_uint8(integral)) == stages[36]["integrated_rgb_sha256"]
            and digest(noisy) == stages[36]["noisy_rgb_sha256"],
            "hero exact 24-sample optical GS8 integral and detector-independent noisy RGB",
        )
    # 90 scheduled ages retain optical observer-only frames with infinite age; main action window is fixed at IDs 36..47.
    ages = np.array(
        [
            np.inf if r["host_used_s"] is None else r["scheduled_center_to_use_ms"]
            for r in wall["frames"]
        ]
    )
    act = ages[36:48]
    geo = read(case / "physics-colliders.json")
    required(
        len(geo["snapshots"]) == 4
        and all(
            ray["hit"] and abs(ray["distance_m"] - ray["expected_distance_m"]) < 0.002
            for s in geo["snapshots"]
            for ray in s["rays"]
        ),
        "physical optical scene witness",
    )
    return {
        "clip": clip,
        "branch": branch,
        "prefix": signature,
        "shutter_index36_ms": int(ms),
        "camera_received_lead_ms": (ON - cams["sim_s"]) * 1000,
        "sensor_shadow_ms": ch["sensor_shadow_ms"],
        "joint_head_count": len(acts),
        "actual_issued_motor_yaw": expected,
        "yaw_motion_deg": float(yaw_change),
        "absolute_pre_yaw_deg": float(prefix_yaw_deg),
        "gyro_z_mean_pulse_rad_s": float(np.mean(omega[span])),
        "preview_host_transport_us": 1e6
        * (cams["host_monotonic_s"] - packet["host_monotonic_s"]),
        "host_shutter_program_lead_ms": 1000 * (wall_open - ready),
        "source_packet_sha256": packet["wire_sha256"],
        "all90_target_writes": len(applied),
        "all90_in_period": int((ages <= 1000 / 30).sum()),
        "post36_47_target_writes": int(np.isfinite(act).sum()),
        "post36_47_within_period": int((act <= 1000 / 30).sum()),
        "post36_47_p95_ms_infinite_as_null": score_sustained.q95(act),
        "first36_age_ms": float(act[0]) if np.isfinite(act[0]) else None,
        "physical_camera_rays": len(errors),
        "optical_first_hit_max_distance_error_m": max(errors),
        "physical_fixed_rays": 48,
        "strict_available_rows": ledger_count,
        "collider_1cm_bad_segments": bounds,
    }


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "registration.sha256"], cwd=ROOT, check=True
    )
    required(
        len(D["clips"]) == 12
        and len(D["order"]) == 36
        and all(
            (ROOT / "cases" / (a + "-" + b) / "load-after.txt").is_file()
            for a, b in D["order"]
        ),
        "wait until ALL 36 terminal events",
    )
    cv2.setNumThreads(1)
    scene_v2.install_renderer()
    cases = {}
    exclusions = {}
    for clip, branch in D["order"]:
        try:
            cases[f"{clip}/{branch}"] = one(clip, branch)
        except Exception as err:
            exclusions[f"{clip}/{branch}"] = str(err)
    paired = {}
    for spec in D["clips"]:
        clip = spec["clip_id"]
        branches = [cases.get(f"{clip}/{s}") for s in ("positive", "negative", "hold")]
        if not all(branches):
            continue
        a, b, h = branches
        eq = {k: len({v["prefix"][k] for v in branches}) == 1 for k in a["prefix"]}
        paired[clip] = {
            "prefix_equal_all": all(eq.values()),
            "fields": eq,
            "positive_minus_hold_yaw_deg": a["yaw_motion_deg"] - h["yaw_motion_deg"],
            "negative_minus_hold_yaw_deg": b["yaw_motion_deg"] - h["yaw_motion_deg"],
            "signed_turn_observed": (
                a["yaw_motion_deg"] - h["yaw_motion_deg"] >= 3
                and b["yaw_motion_deg"] - h["yaw_motion_deg"] <= -3
            ),
        }
    triplets = {}
    for spec in D["clips"]:
        clip = spec["clip_id"]
        r = paired.get(clip, {})
        ok = bool(r and r["prefix_equal_all"] and r["signed_turn_observed"])
        triplets[clip] = {"valid": ok, "per_item": r}
    valid = sum(r["valid"] for r in triplets.values())
    report = {
        "registered_triplets": 12,
        "valid_triplets": valid,
        "all_technical_and_geometric_valid": valid == 12 and not exclusions,
        "assigned_branches": 36,
        "completed_branches": len(cases),
        "unverified": exclusions,
        "triplets": triplets,
        "branches": cases,
        "scope": "Fixed real GS8; native receipt, observed rotation, actual optical and actuator audit. Sensor availability adds the prespecified transport to physical sample time.",
    }
    write_json(ROOT / "audit.json", report)
    print(
        json.dumps(
            {
                "verified_branches": len(cases),
                "valid_triplets": valid,
                "unverified": exclusions,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
