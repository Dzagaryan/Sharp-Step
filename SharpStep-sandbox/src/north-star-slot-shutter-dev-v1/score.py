"""Independent audit of the registered GS6/GS8 motor-slot comparison."""

import hashlib
import importlib.util
import itertools
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
FORK = ROOT.parent / "north-star-preview-forks-v1"
V2 = ROOT.parent / "north-star-collider-scene-dev-v1"
sys.path[:0] = [str(FORK), str(V2), str(ROOT.parents[1] / "control_gs")]
import scene_v2
import score_sustained as core
from validate_clearance import intersect_segments
from render import write_json, CX, CY, FX

module_spec = importlib.util.spec_from_file_location(
    "preview_window_scores", FORK / "audit.py"
)
windows = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(windows)
D = windows.D
CASES = ROOT / "cases-v2"
ROUTES = {"fork-01": "positive", "fork-02": "negative", "fork-03": "hold"}
RANGE = {
    "primary36_47": (36, 47),
    "impulse36_53": (36, 53),
    "all_control36_89": (36, 89),
    "all_camera0_89": (0, 89),
}
MODES = ("fixed", "grid", "command")
read = lambda p: json.loads(p.read_text())
digest = lambda a: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def check(x, msg):
    if not x:
        raise ValueError(msg)


def expected(i, mode, branch):
    return (
        6
        if i >= 36
        and i % 3 == 0
        and (mode == "grid" or (mode == "command" and branch != "hold" and i <= 53))
        else 8
    )


def ages(selection):
    a = [v["age_ms"] if v["age_ms"] is not None else np.inf for v in selection]
    finite = [v for v in a if np.isfinite(v)]
    n = len(a)
    slots = [r for r in selection if r["phase_index"] == 0 and r["id"] >= 36]
    return {
        "all_n": n,
        "used": len(finite),
        "on_time": sum(bool(v <= 1000 / 30) for v in a),
        "on_time_ratio": sum(bool(v <= 1000 / 30) for v in a) / n,
        "all_planned_p95_ms": core.q95(a),
        "all_planned_p95_infinite": core.q95(a) is None,
        "used_p95_ms": core.q95(finite),
        "eligible_early_slots": len(slots),
        "used_first_eligible_slot": sum(r["used_first"] for r in slots),
        "ready_by_slot_start": sum(r["ready_by_first_slot_start"] for r in slots),
        "ready_by_actual_motor_write_if_known": sum(
            r["ready_by_first_exact_write"] is True for r in slots
        ),
        "known_actual_write_end": sum(
            r["ready_by_first_exact_write"] is not None for r in slots
        ),
        "ready_after_next_native_sample": sum(
            r["ready_after_next_native_sample"] for r in slots
        ),
        "within_first_native_5ms_boundary": sum(
            not r["ready_after_next_native_sample"] for r in slots
        ),
    }


def optical_hit(solid_by_name, ray, rotation):
    origin = np.asarray(ray["origin_m"])
    uv = ray["pixel_uv"]
    flu = np.asarray([1.0, (CX - uv[0]) / FX, (CY - uv[1]) / FX])
    direction = rotation.apply(flu / np.linalg.norm(flu))
    np.testing.assert_allclose(ray["direction"], direction, rtol=0.0, atol=2e-7)
    hits = []
    for name, solid in solid_by_name.items():
        lo = np.asarray(solid["min_m"])
        hi = np.asarray(solid["max_m"])
        moving = np.abs(direction) > 1e-12
        if ((origin[~moving] < lo[~moving]) | (origin[~moving] > hi[~moving])).any():
            continue
        left = (lo[moving] - origin[moving]) / direction[moving]
        right = (hi[moving] - origin[moving]) / direction[moving]
        enter = np.minimum(left, right).max()
        leave = np.maximum(left, right).min()
        if leave >= max(0.0, enter):
            hits.append((max(0.0, enter), scene_v2.prim_path(name) + "/geometry/mesh"))
    if direction[2] < -1e-12:
        hits.append(
            (
                (scene_v2.SPEC["bounds_min_m"][2] - origin[2]) / direction[2],
                "/World/ground/terrain/mesh",
            )
        )
    distance, path = min(hits)
    check(ray["hit"] and ray["hit_path"] == path, "wrong first hit from optical center")
    error = abs(distance - ray["distance_m"])
    check(error < 0.002, "physical distance/raster reprojection error above 2mm")
    return float(error)


def cohort_case(clip, mode):
    case = CASES / f"{clip}-{mode}"
    vpath = case / "vision"
    check((case / "finished.txt").is_file(), "No terminal native-success marker")
    commands = read(case / "preview-events.json")
    sample = read(vpath / "photon-stages.json")
    wall = read(vpath / "wall-clock.json")
    ctrl = read(vpath / "controller.json")
    stage = core.ordered(sample["frames"], 90, "photon")
    programs = core.ordered(
        [r for r in commands["events"] if r["kind"] == "slot_choice"],
        90,
        "camera choice",
    )
    entries = core.ordered(ctrl["rows"], 90, "controller")
    host = core.ordered(wall["frames"], 90, "wall")
    arrivals = core.ordered(read(vpath / "async-delivery.json"), 90, "delivery")
    packet = [v for v in commands["events"] if v["kind"] == "issued"][0]
    recv = {
        r["kind"]: r
        for r in commands["events"]
        if r["kind"] in ("motor_received", "observer_received")
    }
    branch = ROUTES[clip]
    yaw = D["preview"]["yaw_magnitudes_rad_s"][branch]
    check(packet["packet"]["yaw_rad_s"] == yaw, "incorrect actual waveform")
    check(
        all(
            v["wire_sha256"] == packet["wire_sha256"]
            and abs(v["sim_s"] - 1.14) < 1e-8
            and v["host_monotonic_s"] >= packet["host_monotonic_s"]
            for v in recv.values()
        )
        and len(recv) == 2,
        "packet path",
    )
    ticks, elapsed = np.array(wall["ticks"]).T
    epoch = wall["epoch_monotonic_s"]
    moments = {
        round(r["sim_s"] * 50): r["host_monotonic_s"]
        for r in commands["image_lateral_applied"]
    }
    for r in commands["events"]:
        if r["kind"] == "motor_written":
            moments.setdefault(round(r["sim_s"] * 50), r["host_monotonic_s"])
    receipts = {r["frame_id"]: r for r in commands["image_lateral_applied"]}
    cap = read(case / "physics-colliders.json")
    check(
        len(cap["snapshots"]) == 4
        and all(
            v["hit"] and abs(v["distance_m"] - v["expected_distance_m"]) < 0.002
            for s in cap["snapshots"]
            for v in s["rays"]
        ),
        "physical ray witness mismatch",
    )
    optical_errors = []
    for snap in cap["snapshots"]:
        em = {v["name"]: v for v in scene_v2.solids()}
        check(
            len(snap["usd"]) == len(em)
            and len(snap["rays"]) == 12
            and len(snap["image_rays"]) == 5,
            "missing physics witnesses",
        )
        rotation = Rotation.from_quat(
            np.asarray(snap["camera_orientation_wxyz"])[[1, 2, 3, 0]]
        )
        optical_errors.extend(
            optical_hit(em, ray, rotation) for ray in snap["image_rays"]
        )
        for witness in snap["rays"]:
            name = witness["name"]
            path = (
                scene_v2.prim_path(name) + "/geometry/mesh"
                if name in em
                else "/World/ground/terrain/mesh"
            )
            check(witness["hit_path"] == path, "fixed probe wrong first hit")
        for v in snap["usd"]:
            b = em[v["name"]]
            check(
                v["collision_enabled"]
                and np.max(
                    np.abs(
                        np.r_[v["usd_min_m"], v["usd_max_m"]]
                        - np.r_[b["min_m"], b["max_m"]]
                    )
                )
                < 0.002,
                "USD collider",
            )
    fpath = case / "physics/trajectory.npz"
    actor = vpath / "all-actor-applications.npz"
    with (
        np.load(fpath) as f,
        np.load(actor) as a,
        np.load(vpath / "frames.npz") as fr,
        np.load(vpath / "photon-rgb.npz") as rgb,
    ):
        t = f["time_s"]
        mc = f["body_command_policy_use_s"]
        xyz = f["camera_position_m"][0]
        q = f["camera_orientation_wxyz"][0]
        body = f["body_command_m_s_rad_s"][0]
        raw = rgb["noisy_rgb"]
        out = rgb["enhanced_rgb"]
        applied = a["applied_sim_s"]
        actions = a["raw_actor_12"]
        check(
            len(applied) == 162
            and len(t) == 649
            and not read(case / "physics/metadata.json")["reset_environments"],
            "incomplete physics",
        )
        hold = (mc >= 1.2 - 1e-9) & (mc < 1.8 - 1e-9)
        np.testing.assert_allclose(
            body[:, 2], np.where(hold, yaw, 0), rtol=0, atol=1e-6
        )
        for obj in scene_v2.solids():
            check(
                not intersect_segments(
                    xyz,
                    np.asarray(obj["min_m"]) - 0.01,
                    np.asarray(obj["max_m"]) + 0.01,
                ).any(),
                "1cm collider margin: " + obj["name"],
            )
        lo, hi = scene_v2.SPEC["bounds_min_m"], scene_v2.SPEC["bounds_max_m"]
        check(((xyz >= lo) & (xyz <= hi)).all(), "camera outside room")
        joint = f["joint_target_issued_rad"][0]
        sim_idx = np.searchsorted(mc, applied - 1.0e-9)
        post = np.searchsorted(t, applied + 0.005 - 1.0e-9)
        np.testing.assert_allclose(
            f["joint_target_rad"][0, post], joint[sim_idx], rtol=0, atol=1e-7
        )
        rest = np.asarray(
            [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            joint[sim_idx], 0.25 * actions + rest, rtol=0, atol=2e-7
        )
        for snap in cap["snapshots"]:
            i = int(np.argmin(np.abs(t - snap["native_s"])))
            np.testing.assert_allclose(
                xyz[i], snap["camera_position_m"], rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                q[i], snap["camera_orientation_wxyz"], rtol=0, atol=1e-7
            )
        centers = (np.arange(90) + 0.5) / 30
        pos, rot = fr["origin"], fr["rotation"]
        pred = np.column_stack([np.interp(centers, t, xyz[:, i]) for i in range(3)])
        np.testing.assert_allclose(pred, pos, rtol=0, atol=2e-7)
        check(
            np.max(
                (
                    Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(centers).inv()
                    * Rotation.from_matrix(rot)
                ).magnitude()
            )
            < 1e-6,
            "optical orientation disagrees with native path",
        )
        static = t <= 1.20 + 1e-9
        cmask = mc < 1.2 - 1e-9
        prefix = {
            k: digest(f[k][0, static])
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
        prefix.update(
            actuator_prefix=digest(actions[applied < 1.2 - 1e-9]),
            body_prefix=digest(body[cmask]),
            rgb_prefix=digest(raw[:36]),
            enhanced_prefix=digest(out[:36]),
        )
        frame = []
        capture_leads = []
        for i, c in enumerate(centers):
            cho = programs[i]
            s = stage[i]
            h = host[i]
            row = entries[i]
            deliv = arrivals[i]
            ms = expected(i, mode, branch)
            check(
                cho["mode"] == mode
                and cho["exposure_ms"] == s["exposure_ms"] == row["exposure_ms"] == ms,
                "intervention failed at frame " + str(i),
            )
            lock = np.floor((c - 0.020) * 200 + 1e-8) / 200.0
            check(
                abs(cho["sim_s"] - lock) < 1e-8 and abs(cho["center_s"] - c) < 1e-8,
                "shutter phase/cutoff",
            )
            if mode == "command" and ms == 6:
                check(
                    recv["observer_received"]["host_monotonic_s"]
                    <= cho["host_monotonic_s"],
                    "command not delivered",
                )
            wall_open = epoch + np.interp(c - ms / 2000, ticks, elapsed)
            wall_close = epoch + np.interp(c + ms / 2000, ticks, elapsed)
            actual_choice = sample["preparation"][str(i)]["wall_camera_choice_ready"]
            capture_leads.append(1000 * (wall_open - actual_choice))
            check(actual_choice < wall_open, "late shutter programming")
            check(
                digest(raw[i]) == s["noisy_rgb_sha256"]
                and digest(out[i]) == s["enhanced_rgb_sha256"] == deliv["rgb_sha256"],
                "actual image payload",
            )
            check(abs(h["sim_center_s"] - c) < 1e-10, "scheduled optical center")
            k = int(np.ceil(c * 50 - 1e-9))
            first = k * 0.020
            first_start = epoch + np.interp(first, ticks, elapsed)
            first_upper = epoch + np.interp(first + 0.005, ticks, elapsed)
            ready = s["wall_target_ready"]
            exact = moments.get(k)
            receipt = receipts.get(i)
            age = None
            use_tick = None
            check(
                (receipt is not None)
                == (h["host_used_s"] is not None)
                == (row["used_s"] is not None),
                "incomplete target motor join",
            )
            if receipt is not None:
                rt = receipt["sim_s"]
                use_tick = round(rt * 50)
                j = np.searchsorted(applied, rt - 1e-8)
                ci = np.searchsorted(mc, rt - 1e-8)
                check(
                    abs(applied[j] - rt) < 1e-8
                    and digest(actions[j]) == receipt["actor_sha256"],
                    "actual raw actor SHA",
                )
                check(
                    abs(body[ci, 1] - receipt["command_lateral_m_s"]) < 1e-6
                    and abs(
                        body[ci, 1]
                        - np.clip(-(row["target_u_px"] - 250) / 276 * 0.10, -0.08, 0.08)
                    )
                    < 1e-6,
                    "lateral motor write",
                )
                check(
                    receipt["host_monotonic_s"] + 1e-8
                    >= deliv["wall_first_poll"]
                    >= ready
                    and abs(receipt["host_monotonic_s"] - epoch - h["host_used_s"])
                    < 1e-7,
                    "actual host receipt",
                )
                age = 1000 * (h["host_used_s"] - c)
            frame.append(
                {
                    "id": i,
                    "phase_index": i % 3,
                    "exposure_ms": ms,
                    "status": row["status"],
                    "age_ms": age,
                    "used_native_tick": use_tick,
                    "first_tick": k,
                    "used_first": bool(use_tick == k),
                    "nominal_first_minus_close_ms": 1000 * (first - c - ms / 2000),
                    "observed_tick_start_minus_close_ms": 1000
                    * (first_start - wall_close),
                    "detector_minus_close_ms": 1000 * (ready - wall_close),
                    "detector_minus_first_start_ms": 1000 * (ready - first_start),
                    "detector_minus_first_write_ms": 1000 * (ready - exact)
                    if exact is not None
                    else None,
                    "detector_minus_first_next_sample_ms": 1000 * (ready - first_upper),
                    "ready_by_first_slot_start": bool(ready <= first_start),
                    "ready_by_first_exact_write": bool(ready <= exact)
                    if exact is not None
                    else None,
                    "ready_after_next_native_sample": bool(ready > first_upper),
                }
            )
        signed = report_prefix_detail(f, raw, out, centers)
        quality = windows.score_windows(
            case,
            None,
            pos,
            rot,
            next(v["scene_seed"] for v in D["clips"] if v["clip_id"] == clip),
        )
    r = {
        "clip": clip,
        "mode": mode,
        "assignment_branch": branch,
        "actor_sha_verified": len(receipts),
        "actuator_ticks": len(applied),
        "native_raw_to_processed_joint_checks": len(applied),
        "physical_fixed_rays": sum(len(s["rays"]) for s in cap["snapshots"]),
        "physical_camera_rays": len(optical_errors),
        "max_camera_raycast_distance_error_m": max(optical_errors),
        "byte_prefix": prefix,
        "prefix_detail": signed,
        "shutters_ms": dict(Counter(r["exposure_ms"] for r in frame)),
        "min_program_lead_ms": min(capture_leads),
        "first_36_observation_only": sum(
            r["status"] == "observation_only" for r in frame[:36]
        ),
        "quality": quality["36"],
        "frames": frame,
    }
    r["periods"] = {k: ages(frame[i : j + 1]) for k, (i, j) in RANGE.items()}
    return r


def report_prefix_detail(f, raw, out, centers):
    t = f["time_s"]
    m = f["body_command_policy_use_s"]
    index = np.searchsorted(t, centers + 0.005, side="right").clip(1, len(t)) - 1
    mi = np.searchsorted(m, centers + 0.005, side="right").clip(1, len(m)) - 1
    xyz = f["camera_position_m"][0]
    quat = f["camera_orientation_wxyz"][0]
    joint = f["joint_target_issued_rad"][0]
    return {
        "rgb": [digest(a) for a in raw],
        "enhanced": [digest(a) for a in out],
        "native_pose": [digest(xyz[: k + 1]) + digest(quat[: k + 1]) for k in index],
        "joint_reference": [digest(joint[: k + 1]) for k in mi],
    }


def group(cases):
    arms = {}
    for mode in MODES:
        sub = [cases.get(clip + "/" + mode) for clip in ROUTES]
        present = [v for v in sub if v and "frames" in v]
        quality = {}
        for key in ("epe_px192", "psnr_db", "retention"):
            values = []
            for r in present:
                m = r["quality"]["metrics"]["output"]
                v = (
                    m[key]
                    if key != "retention"
                    else (
                        m["retained"] / r["quality"]["eligible_tracks"]
                        if r["quality"]["eligible_tracks"]
                        else None
                    )
                )
                if v is not None:
                    values.append(v)
            quality[key] = float(np.mean(values)) if len(values) == 3 else None
        periods = {}
        for name, (i, j) in RANGE.items():
            sel = [f for v in present for f in v["frames"][i : j + 1]]
            if sel:
                p = ages(sel)
                assigned = 3 * (j - i + 1)
                verified = [f["age_ms"] for f in sel if f["age_ms"] is not None]
                route_p95 = [v["periods"][name]["all_planned_p95_ms"] for v in present]
                p["mean_route_p95_ms"] = (
                    float(np.mean(route_p95))
                    if len(route_p95) == 3 and None not in route_p95
                    else None
                )
                p["all_assigned"] = assigned
                p["all_assigned_p95_ms"] = core.q95(
                    verified + [np.inf] * (assigned - len(verified))
                )
                p["on_time_all_assigned"] = p["on_time"] / assigned
                periods[name] = p
        arms[mode] = {
            "scorable_routes": len(present),
            "equal_route_quality": quality,
            "periods": periods,
        }
    return arms


def compare(cases, arms):
    prefixes = {}
    comps = {}
    for clip in ROUTES:
        sub = [cases[clip + "/" + m] for m in MODES]
        if any("frames" not in r for r in sub):
            continue
        pks = sub[0]["byte_prefix"]
        prefixes[clip] = {
            "through_pre_treatment_36": {
                k: len({r["byte_prefix"][k] for r in sub}) == 1 for k in pks
            },
            "pairwise": {},
        }
        for a, b in itertools.combinations(sub, 2):
            first = next(
                (
                    i
                    for i in range(90)
                    if a["frames"][i]["exposure_ms"] != b["frames"][i]["exposure_ms"]
                ),
                None,
            )
            mismatches = {
                k: next(
                    (
                        i
                        for i, (x, y) in enumerate(
                            zip(a["prefix_detail"][k], b["prefix_detail"][k])
                        )
                        if x != y
                    ),
                    None,
                )
                for k in a["prefix_detail"]
            }
            prefixes[clip]["pairwise"][a["mode"] + "-" + b["mode"]] = {
                "first_shutter_difference": first,
                "first_actual_mismatch": mismatches,
                "first_different_applied_tick_frame": next(
                    (
                        i
                        for i, (x, y) in enumerate(zip(a["frames"], b["frames"]))
                        if x["used_native_tick"] != y["used_native_tick"]
                    ),
                    None,
                ),
                "all_states_before_first_shutter_difference_match": all(
                    v is None or v >= (first if first is not None else 90)
                    for v in mismatches.values()
                ),
            }
    for candidate, mode in (
        ("command", "fixed"),
        ("command", "grid"),
        ("grid", "fixed"),
    ):
        if min(arms[k]["scorable_routes"] for k in (candidate, mode)) < 3:
            continue
        cand, base = arms[candidate], arms[mode]
        a, b = cand["equal_route_quality"], base["equal_route_quality"]
        e = (
            b["epe_px192"] - a["epe_px192"]
            if None not in (b["epe_px192"], a["epe_px192"])
            else None
        )
        p = (
            a["psnr_db"] - b["psnr_db"]
            if None not in (a["psnr_db"], b["psnr_db"])
            else None
        )
        r = (
            a["retention"] - b["retention"]
            if None not in (a["retention"], b["retention"])
            else None
        )
        contrasts = {}
        usage = {}
        for name, (lo, hi) in RANGE.items():
            x, y = [z["periods"][name]["all_assigned_p95_ms"] for z in (cand, base)]
            contrasts[name] = y - x if None not in (x, y) else None
            n_new = n_lost = n_earlier = n_later = 0
            for clip in ROUTES:
                for i in range(lo, hi + 1):
                    x, y = [
                        cases[clip + "/" + k]["frames"][i] for k in (candidate, mode)
                    ]
                    if x["phase_index"] == 0 and i >= 36:
                        n_new += x["used_first"] and not y["used_first"]
                        n_lost += y["used_first"] and not x["used_first"]
                    u = (
                        x["used_native_tick"]
                        if x["used_native_tick"] is not None
                        else float("inf")
                    )
                    v = (
                        y["used_native_tick"]
                        if y["used_native_tick"] is not None
                        else float("inf")
                    )
                    n_earlier += u < v
                    n_later += u > v
            usage[name] = {
                "new_first_slot": n_new,
                "lost_first_slot": n_lost,
                "earlier_motor_tick": n_earlier,
                "later_motor_tick": n_later,
            }
        comps[mode if candidate == "command" else "grid_vs_fixed"] = {
            "epe_gain_px192": e,
            "psnr_gain_db": p,
            "retention_gain_fraction": r,
            "pooled_p95_gain_ms": contrasts,
            "pairwise_fresh_use": usage,
        }
    return prefixes, comps


def main():
    cv2.setNumThreads(1)
    scene_v2.install_renderer()
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "registration-v2.sha256"], cwd=ROOT, check=True
    )
    report = {}
    bad = {}
    for clip in ROUTES:
        for mode in MODES:
            key = clip + "/" + mode
            try:
                report[key] = cohort_case(clip, mode)
            except Exception as e:
                bad[key] = f"{type(e).__name__}: {e}"
                report[key] = {"status": "unverified", "reason": bad[key]}
    arms = group(report)
    prefixes, comps = compare(report, arms)
    grid_vs_fixed = comps.pop("grid_vs_fixed", None)
    original = {}
    for f in sorted((ROOT / "cases").glob("*/preview-events.json")):
        choices = [
            (r["mode"], r["exposure_ms"])
            for r in read(f)["events"]
            if r["kind"] == "slot_choice"
        ]
        original[f.parent.name] = {str(k): v for k, v in Counter(choices).items()}
    for r in report.values():
        r.pop("prefix_detail", None)
    complete = not bad and all(
        all(v["through_pre_treatment_36"].values()) for v in prefixes.values()
    )
    payload = {
        "assigned": 9,
        "verified": 9 - len(bad),
        "source_integrity_and_precontrol_identity_pass": complete,
        "all_inputs_identical_until_pairwise_first_shutter_change": complete
        and all(
            row["all_states_before_first_shutter_difference_match"]
            for r in prefixes.values()
            for row in r["pairwise"].values()
        ),
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "registration_sha256": hashlib.sha256(
            (ROOT / "registration-v2.sha256").read_bytes()
        ).hexdigest(),
        "unverified": bad,
        "arms": arms,
        "paired_prefix": prefixes,
        "command_vs": comps,
        "grid_vs_fixed": grid_vs_fixed,
        "cases": report,
        "first_attempt_delivered_modes_counts": original,
        "criterion": "All ranks are inverted-CDF nearest ranks over every scheduled frame in each named interval. Infinite p95 is null with a separate flag. EPE, PSNR and retention are equal route means. Frames 0..35 are read-only. An early slot is the first 50Hz tick strictly following the frame center. Actual first-tick host deadline uses timestamp of an identified motor callback when available; otherwise the next 5ms native sample is only an upper bound. The start is host interpolation at the actual native sample. No deadline for the external maneuver is calibrated.",
    }
    payload["integrity_pass"] = (
        payload["source_integrity_and_precontrol_identity_pass"]
        and payload["all_inputs_identical_until_pairwise_first_shutter_change"]
    )
    if complete:
        rank = arms["command"]["periods"]["primary36_47"]
        full = rank["all_assigned_p95_ms"]
        payload["development_gates"] = {
            "absolute_p95": full is not None and full <= 1000 / 30,
            "in_period_fraction": rank["on_time_all_assigned"] >= 0.95,
            "both_reference_quality": all(
                c["epe_gain_px192"] is not None
                and c["epe_gain_px192"] >= 0.020
                and c["psnr_gain_db"] >= -0.1
                and c["retention_gain_fraction"] >= -0.03
                for c in comps.values()
            ),
            "fastest_reference_5ms": all(
                c["pooled_p95_gain_ms"]["primary36_47"] is not None
                and c["pooled_p95_gain_ms"]["primary36_47"] >= 5
                for c in comps.values()
            ),
        }
    write_json(ROOT / "validation.json", payload)
    print(
        json.dumps(
            {
                "verified": 9 - len(bad),
                "unverified": bad,
                "gates": payload.get("development_gates"),
            }
        )
    )


if __name__ == "__main__":
    main()
