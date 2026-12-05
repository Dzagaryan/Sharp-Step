"""Independent technical, visibility and native actuator audit of all 108 assignments."""

import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
sys.path[:0] = [
    str(RUNS / "north-star-visual-stop-dev-v1"),
    str(RUNS / "north-star-collider-scene-dev-v1"),
    str(ROOT.parents[1] / "control_gs"),
]
import scene_v2
from validate_floor_origin import certified_snapshot
from validate_clearance import intersect_segments

src = importlib.util.spec_from_file_location(
    "registered_ray_witness", RUNS / "north-star-slot-shutter-dev-v1/score.py"
)
rays = importlib.util.module_from_spec(src)
src.loader.exec_module(rays)
read = lambda p: json.loads(p.read_text())
sha = lambda a: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
D = read(ROOT / "design.json")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def near(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def verify_case(spec, branch, arm):
    cid = spec["clip_id"]
    case = ROOT / "cases" / f"{cid}-{branch}-{arm}"
    check(
        (case / "finished.txt").exists() and not (case / "failed.txt").exists(),
        "missing successful terminal marker",
    )
    ident = read(case / "identity.json")
    ctl = read(case / "controller.json")
    bus = read(case / "preview-events.json")
    cam = read(case / "vision/camera.json")
    opt = read(case / "vision/lamp-optics.json")
    meta = read(case / "physics/metadata.json")
    snap = read(case / "physics-colliders.json")["snapshots"]
    heading = D["branches"][branch]
    check(
        meta["seed"] == spec["seed"]
        and meta["initial_pose"] == spec["initial_pose"]
        and not meta["reset_environments"],
        "original body state / physical reset",
    )
    check(
        bus["clip_id"] == ctl["clip_id"] == cid
        and bus["arm"] == ctl["arm"] == arm
        and bus["branch"] == ctl["branch"] == branch,
        "source branch identity",
    )
    check(
        ident["seed"] == spec["seed"]
        and ident["scene_seed"] == cam["seed"] == spec["scene_seed"]
        and abs(ident["signal_s"] - spec["signal_s"]) < 1e-10,
        "assignment identity",
    )
    events = bus["events"]
    epoch = lambda t: [r for r in events if r["kind"] == t]
    check(
        [e["host_monotonic_s"] for e in events]
        == sorted(e["host_monotonic_s"] for e in events),
        "event host order",
    )
    received = {"issued", "motor_received", "shutter_choice", "motor_written"} | (
        {"observer_received"} if arm == "C" else set()
    )
    check({r["kind"] for r in events} == received, "unexpected receiver/hidden routing")
    check(
        set(bus["available_receivers"])
        == ({"motor", "observer"} if arm == "C" else {"motor"}),
        "capabilities",
    )
    check(
        all(len(epoch(k)) == 1 for k in received - {"motor_written"}), "nonunique stage"
    )
    tx = epoch("issued")[0]
    motor = epoch("motor_received")[0]
    commit = epoch("shutter_choice")[0]
    packet = tx["packet"]
    expected = dict(
        plan_id="yaw-step-1.20",
        issued_sim_s=1.14,
        apply_sim_s=1.20,
        end_sim_s=1.80,
        yaw_rad_s=float(heading),
    )
    check(
        packet == expected
        and bus["motor_packet"] == expected
        and bus["shutter_commit"] == cam["hero_shutter"] == commit,
        "schema excludes light/future sensor data",
    )
    wire = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("ascii")
    wire_sha = hashlib.sha256(wire).hexdigest()
    for r in [tx, motor] + epoch("observer_received"):
        check(
            r["packet"] == expected
            and r["wire_sha256"] == wire_sha
            and abs(r["sim_s"] - 1.14) < 1e-9,
            "atomic packet wire or tick",
        )
        check(
            tx["host_monotonic_s"]
            <= r["host_monotonic_s"]
            <= commit["host_monotonic_s"],
            "packet before shutter lock",
        )
    check(
        commit["observer_packet"] == (expected if arm == "C" else None)
        and abs(commit["sim_s"] - 1.195) < 1e-9
        and commit["frame_id"] == 36,
        "cutoff or privileged packet",
    )
    dose = 2 if arm == "S2" or (arm == "C" and heading != 0) else 8
    check(
        commit["exposure_ms"] == dose and cam["rgb_detector"] == "mixture",
        "registered camera rule",
    )
    frames = cam["frames"]
    lamps = opt["frames"]
    check(
        len(frames) == len(lamps) == 102
        and opt["scheduled_state"] == "stop"
        and abs(opt["switch_s"] - spec["signal_s"]) < 1e-9,
        "video length/trigger",
    )
    signature = []
    detections = []
    firstvisible = None
    false = []
    with np.load(case / "vision/camera.npz") as z:
        raw = z["raw_rgb"]
        restored = z["enhanced_rgb"]
        check(
            raw.shape == restored.shape == (102, 216, 384, 3)
            and raw.dtype == restored.dtype == np.uint8,
            "captured arrays",
        )
        for i, (f, g) in enumerate(zip(frames, lamps)):
            ms = dose if i == 36 else 8
            c = (i + 0.5) / 30
            tt = c + ((np.arange(24) + 0.5) / 24 - 0.5) * ms / 1000.0
            check(
                f["frame_id"] == g["frame_id"] == i
                and f["exposure_ms"]
                == g["exposure_ms"]
                == cam["exposure_ms_by_frame"][i]
                == ms,
                "actual shutter assignment",
            )
            near(
                [f["center_s"], f["open_s"], f["close_s"], f["complete_native_s"]],
                [
                    c,
                    c - ms / 2000,
                    c + ms / 2000,
                    np.ceil((c + ms / 2000 - 1e-10) * 200) / 200,
                ],
            )
            near(tt, g["subframe_s"])
            flags = tt >= spec["signal_s"]
            area = np.asarray(g["panel_pixels"])
            check(
                area.shape == (24,)
                and np.array_equal(g["stop_subframes"], flags)
                and g["stop_sample_count"] == int(flags.sum()),
                "external visual event clock",
            )
            visible = flags & (area >= 64)
            check(
                int(visible.sum()) == g["visible_stop_subframes"], "physical visibility"
            )
            if visible.any() and firstvisible is None:
                firstvisible = (i, float(tt[visible][0]))
            if f["decision"] == "stop":
                detections.append(i)
                if not visible.any():
                    false.append(i)
            check(
                f["raw_sha"] == sha(raw[i]) and f["enhanced_sha"] == sha(restored[i]),
                "archived pixel SHA",
            )
            check(
                f["raw_ready_wall_monotonic_s"]
                <= f["enhanced_ready_wall_monotonic_s"]
                <= f["decision_wall_monotonic_s"],
                "capture host order",
            )
            if i == 36:
                check(
                    commit["sim_s"] < f["open_s"]
                    and commit["host_monotonic_s"] < f["raw_ready_wall_monotonic_s"],
                    "hero exposure committed before readout",
                )
            signature.append(f["raw_sha"] + f["enhanced_sha"])
    check(firstvisible is not None, "panel never visible")
    actual = ctl["actual_stop_write"]
    fid = detections[0] if detections else None
    applied = None
    with (
        np.load(case / "physics/trajectory.npz") as f,
        np.load(case / "body-truth.npz") as b,
        np.load(case / "actual-actions.npz") as a,
    ):
        t = f["time_s"]
        xyz = b["root_pos_w"]
        q = b["root_quat_wxyz"]
        vel = b["lin_vel_w"]
        cp = f["camera_position_m"][0]
        cq = f["camera_orientation_wxyz"][0]
        near(t, b["time_s"])
        near(np.diff(t), 0.005)
        near(q, cq, 2e-6)
        near(
            xyz + Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(D["camera_offset_m"]),
            cp,
            2e-6,
        )
        check(
            len(t) == 681
            and np.isfinite(np.r_[xyz.ravel(), q.ravel(), vel.ravel()]).all(),
            "physical camera and base coverage",
        )
        at = a["applied_s"]
        acts = a["raw_actor_12"]
        jt = a["processed_joint_targets_12"]
        cmd = a["command_body_3"]
        host = a["applied_host_monotonic_s"]
        ids = a["frame_id"]
        near(np.diff(at), 0.02)
        check(
            at.shape == (170,) and acts.shape == jt.shape == (170, 12),
            "motion assignment/ticks",
        )
        near(cmd[:, 0], a["requested_vx"])
        near(cmd[:, 1], 0)
        near(
            jt,
            0.25 * acts
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
                dtype="f4",
            ),
            2e-7,
        )
        iz = np.searchsorted(f["body_command_policy_use_s"], at - 1e-8)
        near(f["body_command_m_s_rad_s"][0, iz], cmd, 1e-7)
        near(f["joint_target_issued_rad"][0, iz], jt, 2e-7)
        near(f["joint_target_rad"][0, np.searchsorted(t, at + 0.005 - 1e-8)], jt, 2e-7)
        if actual is None:
            check(
                fid is None
                and not (ids >= 0).any()
                and np.allclose(cmd[:, 0], D["speed_m_s"]),
                "unlogged physical reaction",
            )
        else:
            applied = actual["native_s"]
            j = int(round(applied * 50))
            poll = ctl["first_poll"]
            release = ctl["release"]
            check(
                fid
                == cam["first_stop"]["frame_id"]
                == ctl["first_stop"]["frame_id"]
                == poll["frame_id"]
                == release["frame_id"]
                == actual["frame_id"]
                == ids[j]
                and (ids >= 0).sum() == 1,
                "single real response",
            )
            near(applied, at[j])
            near(applied, release["native_s"])
            near(applied, poll["native_s"])
            near(applied, np.ceil((frames[fid]["complete_native_s"] - 1e-9) * 50) / 50)
            check(
                actual["actor_sha256"] == sha(acts[j])
                and actual["joint_sha256"] == sha(jt[j])
                and abs(host[j] - actual["host_monotonic_s"]) < 1.0e-7,
                "stop actor receipt",
            )
            check(
                frames[fid]["decision_wall_monotonic_s"]
                <= poll["host_monotonic_s"]
                <= release["host_monotonic_s"]
                <= actual["host_monotonic_s"],
                "cause of physical STOP",
            )
            near(cmd[:j, 0], D["speed_m_s"], 1.0e-7)
            near(cmd[j:, 0], 0)
        active = (at >= 1.2 - 1e-9) & (at < 1.8 - 1e-9) & (cmd[:, 0] != 0)
        near(cmd[:, 2], np.where(active, heading, 0), 1.0e-7)
        for r in epoch("motor_written"):
            j = int(round(r["sim_s"] * 50))
            near(at[j], r["sim_s"])
            near(host[j], r["host_monotonic_s"], 1e-7)
            near(cmd[j], r["actual_body"], 1e-7)
            check(
                r["actor_sha256"] == sha(acts[j])
                and r["joint_sha256"] == sha(jt[j])
                and r["frame_id"] == ids[j],
                "each yaw/stop motor receipt",
            )
            if j == 60:
                check(
                    motor["host_monotonic_s"] < r["host_monotonic_s"]
                    and commit["host_monotonic_s"] < r["host_monotonic_s"],
                    "true motor write after shutter lock",
                )
        check(
            {round(r["sim_s"] * 50) for r in epoch("motor_written")}
            == set((60, 61, 62, 63, 64, 65, 89, 90))
            | ({round(applied * 50)} if applied is not None else set()),
            "all registered signed motor probes",
        )
        k = t <= 1.195 + 1e-10
        pre = t <= 1.2 + 1e-10
        am = at < 1.2 - 1e-9
        physical = {
            tag: f[tag][0]
            for tag in (
                "imu",
                "joints",
                "contacts_n",
                "foot_position_b_m",
                "joint_target_rad",
            )
        }
        hpre = {
            tag: sha(v[k])
            for tag, v in {**physical, "root": xyz, "quat": q, "velocity": vel}.items()
        }
        hto = {
            tag: sha(v[pre])
            for tag, v in {**physical, "root": xyz, "quat": q, "velocity": vel}.items()
        }
        hpre.update(
            motor=sha(acts[am]),
            command=sha(cmd[am]),
            raw_and_restored_36=hashlib.sha256(
                "".join(signature[:36]).encode()
            ).hexdigest(),
        )
        # Retain SHA at every optional reconstructible causal sensor pattern. Fixed-S cameras consumed no sensor packet.
        histories = {}
        for tag, stride, lat in [
            ("imu", 20, 0.02),
            ("joints", 4, 0.02),
            ("contacts_n", 2, 0.005),
        ]:
            sel = (np.arange(len(t)) % stride == 0) & (t + lat <= 1.195 + 1e-10)
            histories[tag] = sha(physical[tag][sel])
        check(len(snap) == 4, "native geometry snapshots")
        masked = 0
        zero = 0
        projected = []
        em = {v["name"]: v for v in scene_v2.solids()}
        for obj in em.values():
            check(
                not intersect_segments(
                    cp, np.asarray(obj["min_m"]) - 0.01, np.asarray(obj["max_m"]) + 0.01
                ).any(),
                "camera 1cm margin " + obj["name"],
            )
        lo, hi = (
            np.asarray(scene_v2.SPEC["bounds_min_m"]),
            np.asarray(scene_v2.SPEC["bounds_max_m"]),
        )
        check(
            ((cp > lo + 0.01) & (cp < hi - 0.01)).all(),
            "camera outside room or 1cm boundary",
        )
        for shot in snap:
            check(
                certified_snapshot(scene_v2, shot),
                "uncertified static or occluded floor probe",
            )
            i = int(round(shot["native_s"] * 200))
            near(shot["camera_position_m"], cp[i], 2e-7)
            near(shot["camera_orientation_wxyz"], cq[i], 2e-7)
            for probe in shot["rays"]:
                if probe["name"] == "flat_terrain" and "/Robot/" in probe["hit_path"]:
                    masked += 1
                    zero += int(probe["distance_m"] == 0)
            for ray in shot["image_rays"]:
                projected.append(
                    rays.optical_hit(em, ray, Rotation.from_quat(cq[i][[1, 2, 3, 0]]))
                )
        check(len(projected) == 20, "optical ray probes")
        pos = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        yaw = np.unwrap(np.arctan2(pos[:, 1, 0], pos[:, 0, 0]))
        rot = float(np.rad2deg(np.interp(1.8, t, yaw) - np.interp(1.20, t, yaw)))
        end = spec["signal_s"] + 1.4
        tw = np.r_[spec["signal_s"], t[(t > spec["signal_s"]) & (t < end)], end]
        advance = float(
            np.max(
                np.interp(tw, t, xyz[:, 0]) - np.interp(spec["signal_s"], t, xyz[:, 0])
            )
        )
        full = {
            k: sha(v)
            for k, v in {
                **physical,
                "root": xyz,
                "quat": q,
                "velocity": vel,
                "command": cmd,
                "raw_actor": acts,
                "joints_issued": jt,
            }.items()
        }
    record = dict(
        route=cid,
        branch=branch,
        arm=arm,
        yaw_command_rad_s=heading,
        wire_sha256=wire_sha,
        has_observer_pipe=arm == "C",
        pub_native_s=tx["sim_s"],
        motor_received_s=motor["sim_s"],
        observer_received_s=epoch("observer_received")[0]["sim_s"]
        if arm == "C"
        else None,
        shutter_lock_s=commit["sim_s"],
        hero_ms=dose,
        full_camera_count=len(frames),
        raw_sensor_cutoff=hpre,
        pre_yaw_physics=hto,
        reconstructible_sensor_view=histories,
        physical_trajectory_hashes=full,
        full_pixel_sha=hashlib.sha256("".join(signature).encode()).hexdigest(),
        native_actor_writes=len(at),
        actual_nonzero_yaw_writes=int(np.count_nonzero(cmd[:, 2])),
        actual_yaw_change_1p2_to_1p8_deg=rot,
        optical_first_red_frame_id=firstvisible[0],
        first_visible_sample_s=firstvisible[1],
        rgb_stop_id=fid,
        false_detection_frames=false,
        external_light_s=spec["signal_s"],
        stop_native_s=applied,
        periods_before_stop=(
            round((applied - 1.2) / 0.02) if applied is not None else None
        ),
        motor_from_source_issue_ms=1000 * (applied - 1.14)
        if applied is not None
        else None,
        motor_from_yaw_onset_ms=1000 * (applied - 1.20)
        if applied is not None
        else None,
        motor_from_light_ms=1000 * (applied - spec["signal_s"])
        if applied is not None
        else None,
        from_actual_frame_center_ms=1000 * (applied - frames[fid]["center_s"])
        if applied is not None
        else None,
        x_forward_excursion_m=advance,
        floor_probes_occluded=masked,
        floor_probes_origin_inside=zero,
        world_ray_count=48,
        camera_ray_count=20,
        camera_raycast_max_error_m=float(max(projected)),
    )
    return record


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "physical-audit-registration.sha256"],
        cwd=ROOT,
        check=True,
    )
    check(
        len(D["order"]) == 108
        and all(
            any(
                (ROOT / "cases" / ("-".join(a)) / m).is_file()
                for m in ("finished.txt", "failed.txt")
            )
            for a in D["order"]
        ),
        "wait for all 108 assigned terminal outcomes",
    )
    groups = {}
    reports = {}
    bad = {}
    table = []
    for sp in D["clips"]:
        route = sp["clip_id"]
        rows = {}
        for branch, arm in itertools.product(D["branches"], D["arms"]):
            key = f"{route}/{branch}/{arm}"
            try:
                r = verify_case(sp, branch, arm)
                rows[branch, arm] = r
                reports[key] = r
                table.append(
                    dict(
                        route=route,
                        branch=branch,
                        arm=arm,
                        verified=True,
                        reason="",
                        ms=r["hero_ms"],
                        surfaces=r["floor_probes_occluded"],
                        zero_rays=r["floor_probes_origin_inside"],
                        frame_stop=r["rgb_stop_id"],
                        age_light_ms=r["motor_from_light_ms"],
                        age_center_ms=r["from_actual_frame_center_ms"],
                        yaw_ticks=r["actual_nonzero_yaw_writes"],
                        root_x_m=r["x_forward_excursion_m"],
                    )
                )
            except Exception as e:
                bad[key] = f"{type(e).__name__}: {e}"
                table.append(
                    dict(
                        route=route,
                        branch=branch,
                        arm=arm,
                        verified=False,
                        reason=bad[key],
                    )
                )
        common = (
            {
                k: len({json.dumps(r[k], sort_keys=True) for r in rows.values()}) == 1
                for k in (
                    "raw_sensor_cutoff",
                    "pre_yaw_physics",
                    "reconstructible_sensor_view",
                )
            }
            if len(rows) == 9
            else {}
        )
        twin = {}
        if len(rows) == 9:
            for b in D["branches"]:
                a, z = rows[b, "C"], rows[b, ("S8" if b == "hold" else "S2")]
                twin[b] = dict(
                    actual_shutter_ms=a["hero_ms"],
                    pose_sensor_and_all_actions_match=a["physical_trajectory_hashes"]
                    == z["physical_trajectory_hashes"],
                    all_captured_rgb_match=a["full_pixel_sha"] == z["full_pixel_sha"],
                    actual_stop_frame_and_native_time_match=(
                        a["rgb_stop_id"],
                        a["stop_native_s"],
                    )
                    == (z["rgb_stop_id"], z["stop_native_s"]),
                )
        ok = (
            len(rows) == 9
            and all(common.values())
            and all(
                all(v for k, v in d.items() if k != "actual_shutter_ms")
                for d in twin.values()
            )
        )
        groups[route] = dict(
            all_nine_sources=ok,
            same_initial_histories=common,
            c_matching_fixed_twin=twin,
        )
    with (ROOT / "physical-case-audit.csv").open("w") as out:
        w = csv.DictWriter(
            out,
            fieldnames=[
                "route",
                "branch",
                "arm",
                "verified",
                "reason",
                "ms",
                "surfaces",
                "zero_rays",
                "frame_stop",
                "age_light_ms",
                "age_center_ms",
                "yaw_ticks",
                "root_x_m",
            ],
        )
        w.writeheader()
        w.writerows(table)
    doc = dict(
        assigned=108,
        verified=len(reports),
        assigned_routes=12,
        valid_nine_way_groups=sum(r["all_nine_sources"] for r in groups.values()),
        failed_cells=bad,
        groups=groups,
        cases=reports,
    )
    (ROOT / "physical-audit.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
    print(
        "verified",
        len(reports),
        "groups",
        doc["valid_nine_way_groups"],
        "errors",
        bad,
        flush=True,
    )


if __name__ == "__main__":
    main()
