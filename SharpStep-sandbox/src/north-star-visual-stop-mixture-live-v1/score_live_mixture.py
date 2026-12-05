"""Independent matched-path image scoring and registered STOP-clock/actor joins."""

import hashlib
import itertools
import json
from pathlib import Path
import sys
import subprocess
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
DEV = ROOT.parent / "north-star-visual-stop-dev-v1"
PROJECT = ROOT.parents[1]
sys.path[:0] = [str(DEV), str(PROJECT / "restoration"), str(PROJECT / "control_gs")]
import score_stop as native
from render import write_json
from validate_floor_origin import certified_snapshot
from lamp_detector import detect
from validate_clearance import intersect_segments

cv2.setNumThreads(1)
read = lambda p: json.loads(p.read_text())
sha = lambda x: hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
check = native.require
MIX = ROOT.parent / "north-star-visual-stop-mixture-v1"
sys.path.insert(0, str(MIX))
from mixture import MixtureDetector

D = read(MIX / "design.json")


def frac(age):
    return sum(v is not None and v <= 1000 / 30 for v in age) / len(age)


def p95(age):
    a = np.array([v if v is not None else np.inf for v in age])
    v = np.quantile(a, 0.95, method="inverted_cdf")
    return float(v) if np.isfinite(v) else None


def trial(spec, arm):
    key = spec["clip_id"]
    folder = ROOT / "cases" / f"{key}-{arm}"
    vis = folder / "vision"
    t0 = spec["signal_s"]
    ctrl = read(folder / "controller.json")
    cam = read(vis / "camera.json")
    meta = read(folder / "physics/metadata.json")
    wall = read(folder / "wall-clock.json")
    check(
        meta["seed"] == spec["seed"]
        and meta["initial_pose"] == spec["initial_pose"]
        and not meta["reset_environments"],
        "physical identity",
    )
    check(cam["seed"] == spec["scene_seed"], "scene seed")
    check(
        cam["assignment"] == ctrl["assignment"] == arm
        and ctrl["decision_source"] == "delivered_enhanced_RGB",
        "route optical detector assignment",
    )
    detector_file = (
        MIX / "mixture.py" if arm.startswith("mixture") else DEV / "lamp_detector.py"
    )
    check(
        hashlib.sha256(detector_file.read_bytes()).hexdigest()
        == cam["rgb_detector_sha256"],
        "physical code identity",
    )
    decoder = MixtureDetector() if arm.startswith("mixture") else detect
    ingress = read(vis / "optical-ingress.json")
    check(
        ingress["arm"] == "S" and set(ingress["signals"]) == {"imu", "joint", "stance"},
        "all optics use only strict S sensors",
    )
    snaps = read(folder / "physics-colliders.json")["snapshots"]
    check(
        len(snaps) == 2 and all(certified_snapshot(native.scene_v2, s) for s in snaps),
        "stationary geometry audit",
    )
    with (
        np.load(folder / "physics/trajectory.npz") as f,
        np.load(folder / "body-truth.npz") as b,
        np.load(folder / "actual-actions.npz") as a,
        np.load(folder / "wall-clock.npz") as w,
        np.load(vis / "camera.npz") as rgb,
        np.load(vis / "centers.npz") as cf,
    ):
        ticks = b["time_s"]
        p = b["root_pos_w"]
        q = b["root_quat_wxyz"]
        v = b["lin_vel_w"]
        native.close(ticks, f["time_s"])
        for key, (source, stride, delay) in {
            "imu": ("imu", 20, 0.020),
            "joint": ("joints", 4, 0.020),
            "stance": ("contacts_n", 2, 0.005),
        }.items():
            packet = ingress["signals"][key]
            native.close(packet["t"], ticks[::stride])
            native.close(packet["arrived"], ticks[::stride] + delay)
            check(
                packet["sha256"] == sha(f[source][0, ::stride].astype("f4")),
                f"actual {key} source not verified",
            )
        cp = f["camera_position_m"][0]
        cq = f["camera_orientation_wxyz"][0]
        native.close(q, cq, 2e-6)
        native.close(
            p + Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(D["camera_offset_m"]),
            cp,
            2e-6,
        )
        for obj in native.scene_v2.solids():
            check(
                not intersect_segments(
                    cp, np.array(obj["min_m"]) - 0.01, np.array(obj["max_m"]) + 0.01
                ).any(),
                "1cm clearance",
            )
        at = a["applied_s"]
        ah = a["applied_host_monotonic_s"]
        acts = a["raw_actor_12"]
        jt = a["processed_joint_targets_12"]
        cmd = a["command_body_3"]
        check(len(ticks) == 697 and len(at) == 174, "full native and drain")
        iz = np.searchsorted(f["body_command_policy_use_s"], at - 1e-8)
        native.close(f["body_command_m_s_rad_s"][0, iz], cmd)
        native.close(jt, f["joint_target_issued_rad"][0, iz])
        native.close(
            jt, f["joint_target_rad"][0, np.searchsorted(ticks, at + 0.005 - 1.0e-8)]
        )
        native.close(
            jt,
            0.25 * acts
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
                dtype="f4",
            ),
            2e-7,
        )
        host = w["observed_host_monotonic_s"]
        native.close(ticks, w["native_time_s"])
        check((np.diff(host) > 0).all(), "time order")
        centers = (np.arange(102) + 0.5) / 30
        cx = cf["position_m"]
        rot = cf["rotation"]
        native.close(native.point(ticks, cp, centers), cx, 2e-7)
        check(
            np.max(
                (
                    Slerp(ticks, Rotation.from_quat(cq[:, [1, 2, 3, 0]]))(centers).inv()
                    * Rotation.from_matrix(rot)
                ).magnitude()
            )
            < 1.0e-6,
            "native centers",
        )
        epoch = wall["epoch_monotonic_s"]
        k = np.searchsorted(ticks, t0 - 1e-10)
        bounds = [k, k] if abs(ticks[k] - t0) < 1e-9 else [k - 1, k]
        wh = host[bounds]
        native.close(wh, wall["event_observed_host_bracket"])
        native.close(epoch + t0, wall["event_host_scheduled"])
        native.close(np.interp(t0, ticks, host), wall["event_observed_host_interp"])
        raw = rgb["raw_rgb"]
        out = rgb["enhanced_rgb"]
        rows = cam["frames"]
        check(
            raw.shape == out.shape == (102, 216, 384, 3) and len(rows) == 102,
            "coverage",
        )
        observed = []
        scheduled = []
        native_age = []
        false = []
        found = []
        listed = []
        for i, r in enumerate(rows):
            c = centers[i]
            check(
                r["frame_id"] == i
                and sha(raw[i]) == r["raw_sha"]
                and sha(out[i]) == r["enhanced_sha"],
                "physical image hash",
            )
            native.close(
                [r["center_s"], r["open_s"], r["close_s"]], [c, c - 0.004, c + 0.004]
            )
            check(
                decoder(out[i])["decision"] == r["decision"],
                "independent detector replay",
            )
            if r["decision"] == "stop" and (
                arm.endswith("go") or c + 0.004 - 0.008 / 48 < t0 - 1e-10
            ):
                false.append(i)
            if r["decision"] == "stop":
                found.append(i)
            if r["first_stop_action"]:
                listed.append(i)
            check(
                r["raw_ready_wall_monotonic_s"]
                <= r["enhanced_ready_wall_monotonic_s"]
                <= r["decision_wall_monotonic_s"],
                "RGB wall order",
            )
            h = r["ack_wall_s"]
            if h is not None:
                j = int(round(r["ack_native_s"] * 50))
                check(
                    sha(acts[j]) == r["ack_actor_sha256"]
                    and abs(ah[j] - h) < 1e-7
                    and r["decision_wall_monotonic_s"] <= r["poll_wall_s"] <= h,
                    "captured ACK not joined to physical motor",
                )
            observed.append(
                1000 * (h - np.interp(c, ticks, host)) if h is not None else None
            )
            scheduled.append(1000 * (h - epoch - c) if h is not None else None)
            native_age.append(1000 * (r["ack_native_s"] - c) if h is not None else None)
        r = ctrl["actual_stop_write"]
        used = None
        timing = None
        if r is not None:
            fid = r["frame_id"]
            rr = rows[fid]
            used = float(r["native_s"])
            j = int(round(used * 50))
            stamp = r["host_monotonic_s"]
            check(
                found
                and fid == found[0]
                and listed == [fid]
                and a["frame_id"][j] == fid
                and sha(acts[j]) == r["actor_sha256"]
                and sha(jt[j]) == r["joint_sha256"]
                and abs(ah[j] - stamp) < 1e-7
                and rr["first_stop_action"]
                and rr["ack_actor_sha256"] == r["actor_sha256"],
                "real first STOP action",
            )
            check(
                np.allclose(cmd[:j, 0], D["speed_m_s"]) and np.allclose(cmd[j:, 0], 0),
                "actual change in body command",
            )
            bnds = [float((stamp - wh[-1]) * 1000), float((stamp - wh[0]) * 1000)]
            age = 1000 * (used - t0)
            timing = dict(
                frame=fid,
                native_event_age_ms=age,
                native_center_age_ms=1000 * (used - centers[fid]),
                host_event_age_bracket_ms=bnds,
                host_event_age_interpolated_ms=1000
                * (stamp - np.interp(t0, ticks, host)),
                host_event_age_scheduled_ms=1000 * (stamp - epoch - t0),
                host_center_age_observed_ms=observed[fid],
                host_center_age_scheduled_ms=scheduled[fid],
                host_raw_to_motor_ms=1000 * (stamp - rr["raw_ready_wall_monotonic_s"]),
                host_enhanced_to_motor_ms=1000
                * (stamp - rr["enhanced_ready_wall_monotonic_s"]),
                host_detector_to_motor_ms=1000
                * (stamp - rr["decision_wall_monotonic_s"]),
            )
        else:
            check(
                not listed and np.allclose(cmd[:, 0], D["speed_m_s"]),
                "missed response classification",
            )
        for i, r0 in enumerate(rows):
            prep = cam["preparations"][str(i)]
            check(
                prep["ms"] == 8
                and prep["native_called_s"] < r0["open_s"]
                and prep["host_maps_ready_s"] < np.interp(r0["open_s"], ticks, host),
                "causal GS8 precomputation",
            )
        check(
            all(
                r0["ack_wall_s"] is None
                or r0["ack_wall_s"]
                >= r0["poll_wall_s"]
                >= r0["decision_wall_monotonic_s"]
                for r0 in rows
            ),
            "poll wall consistency",
        )
        remap = {
            k: f[k][0]
            for k in (
                "imu",
                "joints",
                "contacts_n",
                "joint_target_rad",
                "foot_position_b_m",
            )
        }
        state = dict(
            time=ticks,
            pos=p,
            quat=q,
            velocity=v,
            cmd=cmd,
            raw=acts,
            at=at,
            joint=jt,
            other=remap,
            frames=[
                dict(
                    close_s=r["close_s"],
                    raw_sha=r["raw_sha"],
                    enhanced_sha=r["enhanced_sha"],
                )
                for r in rows
            ],
            used=used,
        )
    return dict(
        route=key,
        arm=arm,
        first_red=found[0] if found else None,
        fully_pre_event_false_stop=false,
        terminal=timing,
        classification_frames=found,
        fps=wall["fps_capture_centers_101_intervals"],
        ack_throughput_fps=(101 / (rows[-1]["ack_wall_s"] - rows[0]["ack_wall_s"]))
        if all(r0["ack_wall_s"] is not None for r0 in rows)
        else None,
        last_native_ack=rows[-1]["ack_native_s"],
        last_center=rows[-1]["center_s"],
        last_observed_center_age_ms=observed[-1],
        ingress_channels=sorted(ingress["signals"]),
        real_time_factor=wall["rtf_full_native"],
        observed_ages_ms=observed,
        scheduled_ages_ms=scheduled,
        native_ages_ms=native_age,
        planned_n=102,
        fresh_acks=sum(x is not None for x in observed),
        all_acks_within_period=sum(x is not None and x <= 1000 / 30 for x in observed),
        all_ack_p95_ms=p95(observed),
    ), state


METHODS = ("standard", "mixture")
ARMS = ("standardstop", "mixturestop", "standardgo", "mixturego")


def baseline(spec):
    folder = MIX / "cases" / (spec["clip_id"] + "-idealstop")
    with (
        np.load(folder / "body-truth.npz") as b,
        np.load(folder / "actual-actions.npz") as a,
        np.load(folder / "physics/trajectory.npz") as f,
    ):
        return dict(
            time=b["time_s"],
            pos=b["root_pos_w"],
            quat=b["root_quat_wxyz"],
            velocity=b["lin_vel_w"],
            cmd=a["command_body_3"],
            at=a["applied_s"],
            raw=a["raw_actor_12"],
            other={
                k: f[k][0]
                for k in (
                    "imu",
                    "joints",
                    "contacts_n",
                    "joint_target_rad",
                    "foot_position_b_m",
                )
            },
        )


def shared(a, b, cut):
    n = min(len(a["at"]), len(b["at"]))
    d = np.flatnonzero(np.any(a["cmd"][:n] != b["cmd"][:n], axis=1))
    stop = a["at"][d[0]] if d.size else min(a["time"][-1], b["time"][-1])
    ni = np.searchsorted(a["time"], stop + 1e-9, side="right")
    ac = np.searchsorted(a["at"], stop - 1e-9)
    phys = (
        all(
            np.array_equal(a[k][:ni], b[k][:ni])
            for k in ("time", "pos", "quat", "velocity")
        )
        and np.array_equal(a["raw"][:ac], b["raw"][:ac])
        and all(
            np.array_equal(a["other"][k][:ni], b["other"][k][:ni]) for k in a["other"]
        )
    )
    ids = [
        i
        for i, v in enumerate(a.get("frames", []))
        if v["close_s"] <= min(cut, stop) + 1e-9
    ]
    pixel = (
        all(
            a["frames"][i][k] == b["frames"][i][k]
            for i in ids
            for k in ("raw_sha", "enhanced_sha")
        )
        if "frames" in b
        else None
    )
    return dict(
        native_equal=phys,
        physical_count=ni,
        pixel_equal=pixel,
        rgb_count=len(ids) if pixel is not None else None,
    )


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "independent-score.sha256"], cwd=ROOT, check=True
    )
    check(
        all(
            any(
                (ROOT / "cases" / f"{s['clip_id']}-{arm}" / f).exists()
                for f in ("finished.txt", "failed.txt")
            )
            for s in D["clips"]
            for arm in ARMS
        ),
        "wait for all 20 terminal records",
    )
    cases = {}
    bad = {}
    contrasts = {}
    prefix = {}
    eligible = []
    late = []
    specific = True
    for spec in D["clips"]:
        cid = spec["clip_id"]
        t0 = spec["signal_s"]
        ideal = baseline(spec)
        axis = native.projection(ideal["time"], ideal["pos"], ideal["quat"], t0)
        zero = native.excursion(ideal, t0, axis, None)["max_forward_m"]
        rows = {}
        states = {}
        for arm in ARMS:
            try:
                row, state = trial(spec, arm)
                row["motion"] = native.excursion(state, t0, axis, state["used"])
                row["excess_vs_native_event_oracle_m"] = (
                    row["motion"]["max_forward_m"] - zero
                )
                row["native_reference_prefix"] = shared(state, ideal, np.inf)
                rows[arm], states[arm] = row, state
            except Exception as e:
                bad[cid + "/" + arm] = f"{type(e).__name__}: {e}"
        pair = {}
        for a, b in itertools.combinations(states, 2):
            pair[a + "/" + b] = shared(
                states[a],
                states[b],
                t0 if a.endswith("go") != b.endswith("go") else np.inf,
            )
        prefix[cid] = pair
        cases[cid] = rows
        if (
            len(rows) != 4
            or not all(r["native_equal"] and r["pixel_equal"] for r in pair.values())
            or not all(
                r["native_reference_prefix"]["native_equal"] for r in rows.values()
            )
        ):
            specific = False
        if not all(
            not r["fully_pre_event_false_stop"]
            and (
                (r["terminal"] is None and not r["classification_frames"])
                if a.endswith("go")
                else r["terminal"] is not None
            )
            for a, r in rows.items()
        ):
            specific = False
        if not all(
            a in rows and rows[a]["terminal"] for a in ("standardstop", "mixturestop")
        ):
            continue
        a, b = rows["standardstop"], rows["mixturestop"]
        x, y = a["terminal"], b["terminal"]
        gain = x["native_event_age_ms"] - y["native_event_age_ms"]
        lo = x["host_event_age_bracket_ms"][0] - y["host_event_age_bracket_ms"][1]
        hi = x["host_event_age_bracket_ms"][1] - y["host_event_age_bracket_ms"][0]
        vals = dict(
            red_samples=spec["assigned_red_subframes"],
            first_frame=[x["frame"], y["frame"]],
            native_motor_gain_ms=gain,
            host_gain_range_ms=[lo, hi],
            scheduled_host_gain_ms=x["host_event_age_scheduled_ms"]
            - y["host_event_age_scheduled_ms"],
            physical_forward_reduction_m=a["motion"]["max_forward_m"]
            - b["motion"]["max_forward_m"],
        )
        contrasts[cid] = vals
        if spec["assigned_red_subframes"] in (4, 12, 20) and gain > 1e-6:
            eligible.append(cid)
        if gain < -1e-6:
            late.append(cid)
    totals = {}
    for method in METHODS:
        allrows = [
            r[a]
            for r in cases.values()
            for a in (method + "stop", method + "go")
            if a in r
        ]
        stoprows = [r.get(method + "stop") for r in cases.values()]
        ages = [x for r in allrows for x in r["observed_ages_ms"]] + [None] * (
            102 * (10 - len(allrows))
        )
        sched = [x for r in allrows for x in r["scheduled_ages_ms"]] + [None] * (
            102 * (10 - len(allrows))
        )
        term = [r["terminal"] if r is not None else None for r in stoprows]

        def terminal_stat(key, side=None):
            return p95(
                [
                    (
                        (t[key][side] if side is not None else t[key])
                        if t is not None
                        else None
                    )
                    for t in term
                ]
            )

        neg = [r.get(method + "go") for r in cases.values()]
        totals[method] = dict(
            assigned_cases=10,
            expected_stop_events=5,
            complete_stop_events=sum(t is not None for t in term),
            assigned_go_cases=5,
            verified_go_cases=sum(r is not None for r in neg),
            false_go_frames=sum(len(r["classification_frames"]) for r in neg if r),
            false_go_motor=sum(r["terminal"] is not None for r in neg if r),
            all_centers=1020,
            acked=sum(v is not None for v in ages),
            within_period=sum(v is not None and v <= 1000 / 30 for v in ages),
            p95_all_centers_observed_ms=p95(ages),
            p95_all_centers_scheduled_ms=p95(sched),
            p95_only_acknowledged_ms=p95([v for v in ages if v is not None])
            if any(v is not None for v in ages)
            else None,
            p95_five_stop_native_event_ms=terminal_stat("native_event_age_ms"),
            p95_five_stop_scheduled_host_event_ms=terminal_stat(
                "host_event_age_scheduled_ms"
            ),
            p95_five_stop_host_interval_ms=[
                terminal_stat("host_event_age_bracket_ms", 0),
                terminal_stat("host_event_age_bracket_ms", 1),
            ],
            p95_five_first_center_observed_ms=terminal_stat(
                "host_center_age_observed_ms"
            ),
            min_capture_fps=min([r["fps"] for r in allrows], default=None),
            max_capture_fps=max([r["fps"] for r in allrows], default=None),
            mean_rtf=float(np.mean([r["real_time_factor"] for r in allrows]))
            if allrows
            else None,
        )
    for method, row in totals.items():
        row["rate_within_period"] = row["within_period"] / row["all_centers"]
        row["video_stream_gate"] = bool(
            row["p95_all_centers_observed_ms"] is not None
            and row["p95_all_centers_observed_ms"] <= 1000 / 30
            and row["rate_within_period"] >= 0.99
        )
        row["per_assignment_under_29p7_fps"] = [
            cid + "/" + arm
            for cid, rr in cases.items()
            for arm, r in rr.items()
            if arm.startswith(method) and r["fps"] < 29.7
        ]
    result = dict(
        assigned=20,
        verified=20 - len(bad),
        failures=bad,
        full_specificity_and_prefix=specific,
        registered_earlier_partial=eligible,
        later_native_stop=late,
        engineering_gate=(not bad and specific and bool(eligible) and not late),
        summary=totals,
        contrast=contrasts,
        common_history=prefix,
        cases=cases,
    )

    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__qualname__)

    (ROOT / "independent-result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=convert) + "\n"
    )
    print(
        "verified cases", 20 - len(bad), bad, "engineering", result["engineering_gate"]
    )


if __name__ == "__main__":
    main()
