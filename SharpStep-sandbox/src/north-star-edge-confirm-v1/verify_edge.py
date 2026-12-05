"""Independently join physical image/visibility, classified packet, true action and dose."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from collections import Counter
import hashlib
import json
import subprocess
import sys
import tempfile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "north-star-window-live-v1"
sys.path[:0] = [
    str(ROOT),
    str(PARENT),
    str(ROOT.parents[1]),
    str(ROOT.parents[1] / "control_gs"),
]
import independent_audit as a
from pixel_detector import PixelDetector
from mixture import MixtureDetector
from heads import LiveHead
from servo_motion import ServoMotion

D = a.read(ROOT / "design.json")
read = a.read
near = a.near
sha = a.sha
THRESHOLD = read(ROOT / "threshold.json")["threshold"]
F = (np.arange(24) + 0.5) / 24 - 0.5
CORN = np.array(
    list(
        product(
            *zip(
                a.scene_v2.SPEC["objects"][0]["min_m"],
                a.scene_v2.SPEC["objects"][0]["max_m"],
            )
        )
    )
)


def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def supply(phys, ticks, arm, cam, raw, enhanced):
    assert (
        not cam["preview_available"]
        and cam["optical_arm"] == cam["policy"] == "S"
        and cam["arm"] == cam["detector"] == arm
    )
    assert cam["classifier_sources"] == (
        {
            p.name: file_sha(p)
            for p in (
                ROOT / "threshold.json",
                ROOT / "pixel_detector.py",
                ROOT.parent / "north-star-edge-signal-v1/edge.py",
            )
        }
        if arm == "E"
        else {}
    )
    ingress = phys["ingress"]
    assert ingress["arm"] == "S" and set(ingress["signals"]) == {
        "imu",
        "joint",
        "stance",
    }
    for k, src, step, delay in [
        ("imu", "imu", 20, 0.020),
        ("joint", "joints", 4, 0.020),
        ("stance", "contacts_n", 2, 0.005),
    ]:
        p = ingress["signals"][k]
        near(p["t"], ticks[::step])
        near(p["arrived"], ticks[::step] + delay)
        assert p["sha256"] == sha(phys[src][::step].astype("f4"))
    with tempfile.TemporaryDirectory() as temp:
        head = LiveHead(
            temp,
            cam["seed"],
            "sensor",
            102,
            capture="motion_s",
            restoration="photon_s",
            light=1000,
            subframes=24,
            trace_only=True,
        )
        motion = ServoMotion()
        motion.channels = head.motion.channels

        def choose(lock):
            i = len(head.plan)
            c = (i + 0.5) / 30
            prep = cam["preparations"][str(i)]
            cand = prep["candidate"]
            near(lock, np.floor((c - 0.020) * 200 + 1e-8) / 200)
            near(cand["cutoff_s"], lock)
            pose = motion.predict(c, lock, "S_joint")
            score = a.proxy(pose)
            near(score, cand["score_px"], 1e-7)
            short = bool(motion.last_valid and score >= a.NOM)
            assert (
                cand["sensor_short"] == short
                and not cand["receipt_seen"]
                and not cand["plan_override"]
            )
            ms = 2 if short else 8
            assert cand["ms"] == prep["ms"] == ms
            return ms, "S" if motion.last_valid else "startup-fixed"

        head.choose = choose
        imu, joints, force = [phys[k] for k in ("imu", "joints", "contacts_n")]
        for j, t in enumerate(ticks):
            head.telemetry(
                t, imu[j, :3], imu[j, 3:], joints[j, :12], joints[j, 12:], force[j]
            )
            before = len(head.plan)
            head.prepare_exposures(t)
            for i in range(before, len(head.plan)):
                row = cam["frames"][i]
                ms = row["exposure_ms"]
                assert head.plan[i]["exposure_ms"] == ms and t < row["open_s"]
                out = head.restored_image(
                    dict(
                        index=i,
                        center=(i + 0.5) / 30,
                        raw=raw[i],
                        cutoff=row["close_s"],
                    ),
                    None,
                )
                assert np.array_equal(out, enhanced[i]), ("postprocess", i)


def physical_state(case):
    with (
        np.load(case / "physics/trajectory.npz") as p,
        np.load(case / "body-truth.npz") as b,
        np.load(case / "actual-actions.npz") as m,
    ):
        t = b["time_s"]
        at = m["applied_s"]
        near(t, p["time_s"])
        assert len(t) == 697 and len(at) == 174
        cmd = m["command_body_3"]
        act = m["raw_actor_12"]
        jt = m["processed_joint_targets_12"]
        idx = np.searchsorted(p["body_command_policy_use_s"], at - 1e-8)
        near(p["body_command_m_s_rad_s"][0, idx], cmd, 1e-7)
        near(p["joint_target_issued_rad"][0, idx], jt, 2e-7)
        near(p["joint_target_rad"][0, np.searchsorted(t, at + 0.005 - 1e-8)], jt, 2e-7)
        near(
            jt,
            0.25 * act
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], "f4"
            ),
            2e-7,
        )
        return dict(
            t=t,
            at=at,
            cmd=cmd,
            act=act,
            jt=jt,
            root=b["root_pos_w"],
            q=b["root_quat_wxyz"],
            vel=b["lin_vel_w"],
            cp=p["camera_position_m"][0],
            cq=p["camera_orientation_wxyz"][0],
            **{k: p[k][0] for k in a.PARAMS},
        )


def prefix(x, y, signals_match=True, event=np.inf):
    dt = np.flatnonzero(np.any(x["cmd"] != y["cmd"], axis=1))
    cut = x["at"][dt[0]] if len(dt) else x["t"][-1]
    ix = x["t"] <= cut + 1e-9
    ax = x["at"] < cut - 1e-9
    for k in ("root", "q", "vel", "cp", "cq", *a.PARAMS):
        assert np.array_equal(x[k][ix], y[k][ix]), (k, cut)
    for k in ("act", "jt"):
        assert np.array_equal(x[k][ax], y[k][ax]), (k, cut)
    rgb = 0
    if "rows" in x and "rows" in y:
        for aa, bb in zip(x["rows"], y["rows"], strict=True):
            if (
                max(aa["close_s"], bb["close_s"])
                > min(cut, np.inf if signals_match else event) + 1e-9
            ):
                continue
            assert (
                aa["exposure_ms"] == bb["exposure_ms"]
                and aa["raw_sha"] == bb["raw_sha"]
                and aa["enhanced_sha"] == bb["enhanced_sha"]
            )
            rgb += 1
    return dict(until_s=cut, motor_repeat=len(dt) == 0, common_rgb=rgb)


def advance(st, t0):
    t = st["t"]
    x = st["root"][:, 0]
    grid = np.r_[t0, t[(t > t0) & (t < t0 + 1.4)], t0 + 1.4]
    return float((np.interp(grid, t, x) - np.interp(t0, t, x)).max())


def optical_probe(world, seed, i, ms, stamp, rot, material, cue, record, raw):
    t = (i + 0.5) / 30 + F * ms / 1000
    xyz = stamp(t)
    rs = rot(t).as_matrix()
    area = []
    edge = []
    projection_clipped = []
    red = []
    z = np.zeros((216, 384, 3), dtype="f8")
    for tt, p, r in zip(t, xyz, rs, strict=True):
        light = material == "stop" and tt >= cue
        cam = world.view
        cam.atlas = world.atlas["stop" if light else "go"]
        cam.paint(p, r)
        z += cam.linear
        yy, xx = np.where(cam.ids == 3)
        area.append(len(yy))
        gap = (
            min(xx.min(), yy.min(), 383 - xx.max(), 215 - yy.max()) if len(xx) else None
        )
        edge.append(int(gap) if gap is not None else None)
        red.append(bool(light))
        u = (CORN - p) @ r
        if (u[:, 0] <= 0.01).any():
            projection_clipped.append(True)
        else:
            pix = [191.5, 107.5] - 276 * u[:, 1:] / u[:, :1]
            projection_clipped.append(
                bool(
                    (pix.min(axis=0) < [-0.5, -0.5]).any()
                    or (pix.max(axis=0) > [383.5, 215.5]).any()
                )
            )
    z /= 24
    assert sha(a.to_uint8(z)) == record["clean_sha"] and sha(
        a.independent_noise(z, seed, i, ms)
    ) == record["raw_sha"] == sha(raw)
    lit = [a for a, on in zip(area, red) if on]
    gap = list(e for e, on in zip(edge, red) if on and e is not None)
    return dict(
        frame=i,
        ms=ms,
        actual_red_samples=sum(red),
        panel_min=min(area),
        panel_max=max(area),
        mean_visible=float(np.mean(area)),
        red_visible_min=min(lit) if lit else None,
        red_visible_max=max(lit) if lit else None,
        red_pixel_time=float(np.mean(np.array(area) * np.array(red))),
        any_red_lit_visible=bool(lit and max(lit) > 0),
        edge18_in_red=bool(gap and min(gap) <= 18),
        minimum_edge_gap=min(gap) if gap else None,
        corners_clipped_in_red=any(c and on for c, on in zip(projection_clipped, red)),
        area_by_sample=area,
    )


def live(spec, branch, arm, material):
    case = ROOT / "cases" / "-".join((spec["clip_id"], branch, arm, material))
    vis = case / "vision"
    identity = read(case / "identity.json")
    assert identity["route"] == spec["clip_id"] and identity["arm"] == arm
    cam = read(vis / "camera.json")
    ctrl = read(case / "controller.json")
    rows = cam["frames"]
    st = physical_state(case)
    assert (
        len(rows) == 102
        and cam["material"] == ctrl["material"] == material
        and cam["seed"] == spec["scene_seed"]
    )
    st["rows"] = rows
    st["ingress"] = read(vis / "optical-ingress.json")
    bus = read(case / "bus.json")
    assert a.channel(bus, arm, branch) is None
    geo = a.geometry(case, st["t"], st["cp"], st["cq"])
    pix = PixelDetector(THRESHOLD) if arm == "E" else MixtureDetector()
    original = MixtureDetector()
    with (
        np.load(vis / "camera.npz") as data,
        np.load(vis / "motor-rgb.npz") as m,
        np.load(case / "wall-clock.npz") as w,
    ):
        raw, enh, motor = data["raw_rgb"], data["enhanced_rgb"], m["enhanced_rgb"]
        ids = m["frame_id"]
        assert ids.tolist() == [
            q["frame_id"] for q in rows if q["ack_wall_s"] is not None
        ]
        assert np.array_equal(enh[ids], motor)
        host = w["observed_host_monotonic_s"]
        near(w["native_time_s"], st["t"])
        assert np.all(np.diff(host) > 0)
        supply(st, st["t"], arm, cam, raw, enh)
        got = []
        overrides = []
        actual_base = []
        no_red = []
        for i, r in enumerate(rows):
            c = (i + 0.5) / 30
            ms = r["exposure_ms"]
            near(
                [r["center_s"], r["open_s"], r["close_s"]],
                [c, c - ms / 2000, c + ms / 2000],
            )
            assert (
                sha(raw[i]) == r["raw_sha"]
                and sha(enh[i]) == r["enhanced_sha"]
                and r["payload_bytes"] == enh[i].nbytes
                and r["sealed"]
            )
            if i in ids:
                assert (
                    r["consumer_rgb_sha256"] == r["enhanced_sha"]
                    and r["publish_before_wall_s"]
                    <= r["poll_wall_s"]
                    <= r["ack_wall_s"]
                    <= r["motor_copy_begin_wall_s"]
                    <= r["motor_copy_end_wall_s"]
                )
            base = original(enh[i])
            doc = pix(enh[i])
            assert all(r[k] == v for k, v in doc.items())
            if base["decision"] == "stop":
                actual_base.append(i)
            if doc["decision"] == "stop":
                got.append(i)
                if base["decision"] != "stop":
                    overrides.append(i)
                if material == "go" or c + F[-1] * ms / 1000 < spec["signal_s"]:
                    no_red.append(i)
        first = got[0] if got else None
        ma = a.motor(case, ctrl, bus, arm, spec, branch, first, rows)
        ref = spec.get("signal_frame", 55)
        first_red = next(
            i
            for i, r in enumerate(rows)
            if (i + 0.5) / 30 + F[-1] * r["exposure_ms"] / 1000 >= spec["signal_s"]
        )
        wanted = {ref - 1, ref, ref + 1, first_red}
        if first is not None:
            wanted.add(first)
        if first is None and material == "stop":
            wanted.update(range(first_red, 102))
        if material == "go" and first is not None:
            wanted.update([max(0, first - 1), min(101, first + 1)])
        world = a.LampWorld(spec["scene_seed"], material, spec["signal_s"])
        stamp = lambda times: np.stack(
            [np.interp(times, st["t"], v) for v in st["cp"].T], axis=1
        )
        rot = Slerp(st["t"], Rotation.from_quat(st["cq"][:, [1, 2, 3, 0]]))
        probes = {
            str(i): optical_probe(
                world,
                spec["scene_seed"],
                i,
                rows[i]["exposure_ms"],
                stamp,
                rot,
                material,
                spec["signal_s"],
                rows[i],
                raw[i],
            )
            for i in sorted(wanted)
        }
        actor = ctrl["actual_stop_write"]
        event = spec["signal_s"]
        wp = np.searchsorted(st["t"], event - 1e-9)
        wix = [wp, wp] if abs(st["t"][wp] - event) < 1e-8 else [wp - 1, wp]
        hr = actor["host_monotonic_s"] if actor else None
        classification = (
            None
            if first is None
            else dict(
                frame=first,
                base=rows[first].get("base", rows[first]["decision"]),
                score=rows[first].get("score"),
                n_red_subframes=probes[str(first)]["actual_red_samples"],
                visible_red=probes[str(first)]["red_pixel_time"],
                tick=ma["first_stop_tick"],
                native_event_age_ms=1000 * (actor["native_s"] - event),
                host_event_bracket_age_ms=[
                    1000 * (hr - host[wix[1]]),
                    1000 * (hr - host[wix[0]]),
                ],
                actor_sha=actor["actor_sha256"],
            )
        )
        return dict(
            arm=arm,
            material=material,
            correct_task=(
                bool(
                    first is not None
                    and not no_red
                    and probes[str(first)]["any_red_lit_visible"]
                )
                if material == "stop"
                else first is None
            ),
            first=classification,
            original_detector_first=actual_base[0] if actual_base else None,
            overrides=overrides,
            pre_cue_or_false=no_red,
            exposures=len(rows),
            actor_count=ma["count"],
            acks=len(ids),
            frame_field=ref,
            first_exposure_at_signal=first_red,
            probes=probes,
            geometry=geo,
            advance_m=advance(st, event),
        ), st


def calibration(spec, branch, dose):
    parent = PARENT if spec["clip_id"] == D["development_anchor"] else ROOT
    folder = parent / "clock" / f"{spec['clip_id']}-{branch}-{dose}"
    st = physical_state(folder)
    d = read(folder / "clock.json")
    t0 = spec["signal_s"]
    k = None if dose == "omit" else int(np.ceil(t0 * 50 - 1e-8)) + int(dose) // 20
    assert d["brake_tick"] == k
    if k is not None:
        assert len(d["actual_markers"]) == 1 and d["actual_markers"][0]["sha"] == sha(
            st["act"][k]
        )
        near(d["actual_markers"][0]["t_s"], st["at"][k])
    else:
        assert not d["actual_markers"]
    speed = np.full(len(st["at"]), spec["speed"])
    if k is not None:
        speed[k:] = 0.0
    near(st["cmd"][:, 0], speed, 1e-7)
    near(
        st["cmd"][:, 2],
        np.where(
            (speed != 0) & (st["at"] >= 1.2 - 1e-9) & (st["at"] < 1.8 - 1e-9),
            D["branches"][branch],
            0,
        ),
        1e-7,
    )
    return dict(
        dose=dose,
        tick=k,
        advance_m=advance(st, t0),
        actual_event_age_ms=1000 * (st["at"][k] - t0) if k is not None else None,
    ), st


def run_group(arg):
    cv2.setNumThreads(1)
    route, branch = arg
    spec = next(z for z in D["clips"] if z["clip_id"] == route)
    outcomes = {}
    states = {}
    for a_, m in product(("S", "E"), ("stop", "go")):
        key = a_ + "/" + m
        outcomes[key], states[key] = live(spec, branch, a_, m)
    pairs = {}
    for key, peer in combinations(states, 2):
        pairs[key + ":" + peer] = prefix(
            states[key],
            states[peer],
            key.split("/")[1] == peer.split("/")[1],
            spec["signal_s"],
        )
    cal = []
    matched = {}
    for dose in D["calibration_doses_ms"]:
        q, st = calibration(spec, branch, dose)
        cal.append(q)
        for k, obs in states.items():
            val = outcomes[k]
            actual = val["first"]
            tick = actual["tick"] if actual else None
            if tick == q["tick"]:
                assert prefix(obs, st)["motor_repeat"]
                assert np.array_equal(obs["act"], st["act"]) and np.array_equal(
                    obs["root"], st["root"]
                )
                matched[k] = dose
    base = cal[0]["advance_m"]
    excess = [q["advance_m"] - base for q in cal]
    bad = next((i for i, d in enumerate(excess[:-1]) if d > 0.05 + 1e-9), len(cal) - 1)
    omit_positive = excess[-1] > 0.05
    for key, val in outcomes.items():
        pos = val["first"]
        val["matched_real_motor_dose_ms"] = matched.get(key)
        val["actuation_within_calibrated_grid"] = key in matched
        val["excess_above_immediate_m"] = val["advance_m"] - base
        val["timely_native_with_positive_omit"] = bool(
            val["material"] == "stop"
            and val["correct_task"]
            and omit_positive
            and pos["tick"] <= cal[bad - 1]["tick"]
        )
    s = outcomes["S/stop"]
    e = outcomes["E/stop"]
    cue = s["probes"][str(s["first_exposure_at_signal"])]
    if cue["red_visible_max"] == 0:
        cls = "invisible"
    elif cue["red_visible_max"] < 64:
        cls = "visible_1_to_63"
    elif cue["edge18_in_red"]:
        cls = "visible_64plus_near_boundary"
    else:
        cls = "visible_64plus_interior"
    return dict(
        route=route,
        branch=branch,
        scene_seed=spec["scene_seed"],
        intervention_calibration=cal,
        omit_positive=omit_positive,
        baseline_max_forward_m=base,
        cue_class=cls,
        visibility_route=cue,
        pairs=pairs,
        outcomes=outcomes,
    )


def safe_group(arg):
    try:
        return run_group(arg)
    except Exception as e:
        import traceback

        return dict(route=arg[0], error=repr(e), trace=traceback.format_exc())


def main():
    assert THRESHOLD == 16.41097101641468
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "independent-freeze.sha256"],
        cwd=ROOT,
        check=True,
    )
    for a_ in D["order"]:
        assert any(
            (ROOT / "cases" / "-".join(a_) / m).exists()
            for m in ("finished.txt", "failed.txt")
        )
    for a_ in D["calibration"]:
        assert any(
            (ROOT / "clock" / "-".join(map(str, a_)) / m).exists()
            for m in ("finished.txt", "failed.txt")
        )
    with ProcessPoolExecutor(max_workers=2) as p:
        trials = list(p.map(safe_group, D["assignments"]))
    valid = [r for r in trials if "error" not in r]
    new = [q for q in valid if q["route"] != D["development_anchor"]]
    rows = [z for r in valid for z in r["outcomes"].values()]
    report = dict(
        assigned_new_routes=8,
        assigned_anchor=1,
        technical_valid_groups=len(valid),
        assigned_live=36,
        assigned_new_calibration=96,
        full_frames=sum(z["exposures"] for z in rows),
        full_motor=sum(z["actor_count"] for z in rows),
        sensor_or_detector_input_failures={
            q["route"]: q["trace"] for q in trials if "error" in q
        },
        classified_new_events=dict(Counter(q["cue_class"] for q in new)),
        newly_detected=[
            q["route"]
            for q in new
            if q["outcomes"]["E/stop"]["correct_task"]
            and not q["outcomes"]["S/stop"]["correct_task"]
        ],
        lost_detections=[
            q["route"]
            for q in new
            if q["outcomes"]["S/stop"]["correct_task"]
            and not q["outcomes"]["E/stop"]["correct_task"]
        ],
        green_false={
            k: [
                q["route"] for q in new if q["outcomes"][k + "/go"]["first"] is not None
            ]
            for k in ("S", "E")
        },
        routes=trials,
    )
    a.write(ROOT / "independent-result.json", report)
    print(
        len(valid),
        "groups",
        report["classified_new_events"],
        {k: v[-400:] for k, v in report["sensor_or_detector_input_failures"].items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
