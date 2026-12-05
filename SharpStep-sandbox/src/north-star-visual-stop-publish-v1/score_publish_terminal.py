"""Independent verification of two publication policies applied to the same sensor image."""

import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "north-star-visual-stop-mixture-live-v1"
sys.path.insert(0, str(PREV))
import score_live_mixture as prior

native = prior.native
read = prior.read
check = native.require
close = native.close
sha = prior.sha
METHODS = ("audit", "eager")
ARMS = ("auditstop", "eagerstop", "auditgo", "eagergo")
PERIOD = 1000 / 30
SPEED = 0.68
CENTERS = (np.arange(102) + 0.5) / 30


def trial(spec, arm):
    cid = spec["clip_id"]
    case = ROOT / "cases" / f"{cid}-{arm}"
    vis = case / "vision"
    cam = read(vis / "camera.json")
    ctrl = read(case / "controller.json")
    meta = read(case / "physics/metadata.json")
    wall = read(case / "wall-clock.json")
    t0 = spec["signal_s"]
    check(
        meta["seed"] == spec["seed"]
        and meta["initial_pose"] == spec["initial_pose"]
        and not meta["reset_environments"],
        "source route",
    )
    check(
        cam["publication"]
        == (
            "future-after-hashes" if arm.startswith("audit") else "future-before-hashes"
        ),
        "actual mode",
    )
    check(
        cam["seed"] == spec["scene_seed"]
        and cam["assignment"] == ctrl["assignment"] == arm,
        "source camera and controller",
    )
    check(
        ctrl["decision_source"] == "delivered_classified_immutable_RGB"
        and cam["rgb_detector_sha256"]
        == hashlib.sha256((prior.MIX / "mixture.py").read_bytes()).hexdigest(),
        "classification source",
    )
    snaps = read(case / "physics-colliders.json")["snapshots"]
    check(
        len(snaps) == 2
        and all(prior.certified_snapshot(native.scene_v2, s) for s in snaps),
        "source colliders",
    )
    ingress = read(vis / "optical-ingress.json")
    check(
        ingress["arm"] == "S" and set(ingress["signals"]) == {"imu", "joint", "stance"},
        "causal optical source",
    )
    with (
        np.load(case / "physics/trajectory.npz") as f,
        np.load(case / "body-truth.npz") as b,
        np.load(case / "actual-actions.npz") as a,
        np.load(case / "wall-clock.npz") as w,
        np.load(vis / "camera.npz") as images,
    ):
        ticks, p, q, v = [
            b[k] for k in ("time_s", "root_pos_w", "root_quat_wxyz", "lin_vel_w")
        ]
        check(len(ticks) == 697, "native grid")
        close(ticks, f["time_s"])
        close(ticks, w["native_time_s"])
        cp = f["camera_position_m"][0]
        close(q, f["camera_orientation_wxyz"][0], 2e-6)
        close(
            p
            + Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(prior.D["camera_offset_m"]),
            cp,
            2e-6,
        )
        for obj in native.scene_v2.solids():
            check(
                not prior.intersect_segments(
                    cp, np.array(obj["min_m"]) - 0.01, np.array(obj["max_m"]) + 0.01
                ).any(),
                "optical clearance",
            )
        other = {
            k: f[k][0]
            for k in (
                "imu",
                "joints",
                "contacts_n",
                "joint_target_rad",
                "foot_position_b_m",
            )
        }
        for name, source, stride, delay in [
            ("imu", "imu", 20, 0.020),
            ("joint", "joints", 4, 0.020),
            ("stance", "contacts_n", 2, 0.005),
        ]:
            ch = ingress["signals"][name]
            close(ch["t"], ticks[::stride])
            close(ch["arrived"], ticks[::stride] + delay)
            check(
                ch["sha256"] == sha(other[source][::stride].astype("f4")),
                "sensor delivery content",
            )
        at, ah, acts, jt, cmd, cause = [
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
        check(len(at) == 174 and np.all(np.diff(ah) > 0), "all motor ticks")
        issued = np.searchsorted(f["body_command_policy_use_s"], at - 1e-8)
        close(f["body_command_m_s_rad_s"][0, issued], cmd)
        close(f["joint_target_issued_rad"][0, issued], jt)
        close(f["joint_target_rad"][0, np.searchsorted(ticks, at + 0.005 - 1e-8)], jt)
        close(
            0.25 * acts
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
                dtype="f4",
            ),
            jt,
            2e-7,
        )
        host = w["observed_host_monotonic_s"]
        check(np.all(np.diff(host) > 0), "observed clock order")
        i = np.searchsorted(ticks, t0 - 1e-10)
        wh = host[[i, i] if abs(ticks[i] - t0) < 1e-9 else [i - 1, i]]
        close(wh, wall["event_observed_host_bracket"])
        close(wall["event_host_scheduled"], wall["epoch_monotonic_s"] + t0)
        close(wall["event_observed_host_interp"], np.interp(t0, ticks, host))
        rgb, enhanced = images["raw_rgb"], images["enhanced_rgb"]
        rows = cam["frames"]
        epoch = wall["epoch_monotonic_s"]
        check(
            len(rows) == 102 and rgb.shape == enhanced.shape == (102, 216, 384, 3),
            "102 complete frame pairs",
        )
        found = []
        false = []
        listed = []
        metric = []
        decoder = prior.MixtureDetector()
        for j, r in enumerate(rows):
            c = CENTERS[j]
            close([r["center_s"], r["open_s"], r["close_s"]], [c, c - 0.004, c + 0.004])
            check(
                isinstance(r["clean_sha"], str)
                and len(bytes.fromhex(r["clean_sha"])) == 32,
                "archived linear digest",
            )
            check(
                r["frame_id"] == j
                and sha(rgb[j]) == r["raw_sha"]
                and sha(enhanced[j]) == r["enhanced_sha"],
                "archival RGB identity",
            )
            check(
                decoder(enhanced[j])["decision"] == r["decision"],
                "independent mixture inference",
            )
            prep = cam["preparations"][str(j)]
            check(
                prep["ms"] == 8
                and prep["native_called_s"] < r["open_s"]
                and prep["host_maps_ready_s"] < np.interp(r["open_s"], ticks, host),
                "causal fixed GS8 preparation",
            )
            if r["decision"] == "stop":
                found.append(j)
                if arm.endswith("go") or c + 0.004 - 0.008 / 48 < t0 - 1e-10:
                    false.append(j)
            if r["first_stop_action"]:
                listed.append(j)
            ack = r["ack_wall_s"]
            observed = float(np.interp(c, ticks, host))
            close(observed, wall["frames"][j]["center_observed_host"])
            close(epoch + c, wall["frames"][j]["center_scheduled_host"])
            if ack is not None:
                m = int(round(r["ack_native_s"] * 50))
                close(ack, ah[m])
                close(r["ack_native_s"], at[m])
                check(
                    sha(acts[m]) == r["ack_actor_sha256"]
                    and r["decision_wall_monotonic_s"] <= r["poll_wall_s"] <= ack,
                    "native motor ACK",
                )
            metric.append(
                dict(
                    frame=j,
                    observed_age_ms=1000 * (ack - observed)
                    if ack is not None
                    else None,
                    scheduled_age_ms=1000 * (ack - epoch - c)
                    if ack is not None
                    else None,
                    **frame_stages(r, arm),
                )
            )
        stop = ctrl["actual_stop_write"]
        terminal = None
        used = None
        if stop is not None:
            fid = stop["frame_id"]
            m = int(round(stop["native_s"] * 50))
            hr = rows[fid]["ack_wall_s"]
            used = at[m]
            check(
                found
                and fid == found[0]
                and listed == [fid]
                and cause[m] == fid
                and sha(acts[m]) == stop["actor_sha256"]
                and sha(jt[m]) == stop["joint_sha256"],
                "actual first classified cause",
            )
            close(ah[m], hr)
            close(ah[m], stop["host_monotonic_s"])
            close(cmd[:m, 0], SPEED)
            close(cmd[m:, 0], 0)
            terminal = dict(
                frame=fid,
                raw_sha=rows[fid]["raw_sha"],
                payload_sha=rows[fid]["enhanced_sha"],
                native_event_ms=1000 * (used - t0),
                host_event_interval_ms=[1000 * (hr - wh[1]), 1000 * (hr - wh[0])],
                host_event_interp_ms=1000 * (hr - np.interp(t0, ticks, host)),
                host_event_sched_ms=1000 * (hr - epoch - t0),
                native_center_ms=1000 * (used - CENTERS[fid]),
                host_center_ms=metric[fid]["observed_age_ms"],
                actor_sha=sha(acts[m]),
            )
        else:
            close(cmd[:, 0], SPEED)
            check(not listed and np.all(cause < 0), "no first STOP source")
        state = dict(
            time=ticks,
            pos=p,
            quat=q,
            velocity=v,
            cmd=cmd,
            raw=acts,
            at=at,
            other=other,
            frames=[
                {k: r[k] for k in ("close_s", "raw_sha", "enhanced_sha")} for r in rows
            ],
            used=used,
        )
        elapsed = wall["fps_capture_centers_101_intervals"]
        return dict(
            route=cid,
            arm=arm,
            false_frames=false,
            stops=found,
            terminal=terminal,
            frames=metric,
            fps_centers=elapsed,
            rtf=wall["rtf_full_native"],
            ack_fps=101 / (rows[-1]["ack_wall_s"] - rows[0]["ack_wall_s"])
            if all(r["ack_wall_s"] is not None for r in rows)
            else None,
            queue=queue_stages(rows, float(host[-1])),
        ), state


def frame_stages(r, arm):
    decision = r["decision_wall_monotonic_s"]
    sealed = r["payload_ready_wall_s"]
    a, b = r["publish_before_wall_s"], r["publish_after_wall_s"]
    start, end = r["audit_start_wall_s"], r["audit_end_wall_s"]
    ack = r["ack_wall_s"]
    delivered = r["first_delivered_wall_s"]
    check(
        delivered >= a and (ack is None or delivered <= r["poll_wall_s"]),
        "delivery after publish initiation and before consumption",
    )
    check(
        r["raw_ready_wall_monotonic_s"]
        <= r["enhanced_ready_wall_monotonic_s"]
        <= decision
        <= sealed
        <= a
        <= b,
        "ready immutable RGB publication order",
    )
    check(
        sealed <= start <= end
        and (end <= a if arm.startswith("audit") else b <= start),
        "assigned audit order",
    )
    if ack is not None:
        poll = r["poll_wall_s"]
        begin = r["motor_copy_begin_wall_s"]
        final = r["motor_copy_end_wall_s"]
        check(
            r["sealed"] is True and r["payload_bytes"] == 216 * 384 * 3,
            "complete immutable payload",
        )
        check(
            r["poll_enter_wall_s"]
            <= poll
            <= r["poll_exit_wall_s"]
            <= ack
            <= begin
            <= final
            and a <= poll,
            "consumer and motor copy wall order",
        )
        check(r["consumer_rgb_sha256"] == r["enhanced_sha"], "motor copy hash")
    return dict(
        ready_to_publish_ms=1000 * (a - sealed),
        publish_call_ms=1000 * (b - a),
        completion_to_publish_ms=1000 * (a - r["enhanced_ready_wall_monotonic_s"]),
        publish_to_delivery_ms=1000 * (delivered - a),
        audit_ms=1000 * (end - start),
        finish_after_publish_ms=1000 * (end - b),
        ack_before_audit_finished=ack < end if ack is not None else None,
        poll_before_audit_finished=r["poll_wall_s"] < end if ack is not None else None,
        publish_to_poll_ms=1000 * (r["poll_wall_s"] - a) if ack is not None else None,
        ack_to_copy_ms=1000 * (r["motor_copy_end_wall_s"] - ack)
        if ack is not None
        else None,
    )


def queue_stages(rows, final_host):
    ordered = lambda key: all(
        rows[i][key] <= rows[i + 1][key] for i in range(len(rows) - 1)
    )
    check(
        ordered("publish_before_wall_s") and ordered("audit_end_wall_s"), "output FIFO"
    )
    started = np.array([r["audit_start_wall_s"] for r in rows])
    ended = np.array([r["audit_end_wall_s"] for r in rows])
    published = np.array([r["publish_before_wall_s"] for r in rows])
    pending = [
        int(((published <= stamp) & (ended > stamp)).sum()) for stamp in published
    ]
    return dict(
        final_host_minus_last_audit_ms=1000 * (final_host - ended[-1]),
        max_published_pending_audit=max(pending),
        tail_audit_end_vs_last_ack_ms=1000 * (ended[-1] - rows[-1]["ack_wall_s"])
        if rows[-1]["ack_wall_s"] is not None
        else None,
        max_serial_audits=max(
            int(((started <= s) & (ended > s)).sum()) for s in started
        ),
        completed_audits=len(rows),
    )


def callback_copies(spec, arm, state):
    vis = ROOT / "cases" / (spec["clip_id"] + "-" + arm) / "vision"
    cam = read(vis / "camera.json")
    rs = cam["frames"]
    pol = read(vis / "poll-events.json")
    pollrows = (
        pol["ticks"]
        if isinstance(pol, dict) and "ticks" in pol
        else pol["events"]
        if isinstance(pol, dict)
        else pol
    )
    check(len(pollrows) == len(state["at"]) + 1, "174 actuations plus a terminal poll")
    terminal = pollrows[-1]
    close(terminal["native_s"], 3.48)
    check(
        terminal["consumed_ids"] == []
        and terminal["enter_wall_s"] <= terminal["exit_wall_s"],
        "terminal poll must be empty after last actual motor write",
    )
    consumed = []
    for tick, at in zip(pollrows[:-1], state["at"], strict=True):
        close(tick["native_s"], at)
        check(tick["enter_wall_s"] <= tick["exit_wall_s"], "poll wall bracket")
        for i in tick["consumed_ids"]:
            r = rs[i]
            close(r["poll_enter_wall_s"], tick["enter_wall_s"])
            close(r["poll_exit_wall_s"], tick["exit_wall_s"])
            close(r["ack_native_s"], at)
            check(
                r["ack_wall_s"] is not None
                and r["poll_wall_s"] >= r["publish_before_wall_s"],
                "polled committed payload",
            )
            consumed.append(i)
    with np.load(vis / "motor-rgb.npz") as lib:
        ids = lib["frame_id"]
        payload = lib["enhanced_rgb"]
        check(
            consumed
            == list(ids)
            == [i for i, r in enumerate(rs) if r["ack_wall_s"] is not None],
            "full consumer inventory and order",
        )
        for i, arr in zip(ids, payload, strict=True):
            check(
                arr.shape == (216, 384, 3)
                and sha(arr) == rs[i]["enhanced_sha"] == rs[i]["consumer_rgb_sha256"],
                "copy read at motor mismatches archived source",
            )
    return dict(
        poll_ticks=len(pollrows) - 1,
        terminal_empty_polls=1,
        consumed=len(consumed),
        empty_polls=sum(not p["consumed_ids"] for p in pollrows),
        max_frames_per_poll=max(len(p["consumed_ids"]) for p in pollrows),
    )


def quantile(values, p=0.95):
    if not values:
        return None
    v = np.quantile(
        [np.inf if x is None else x for x in values], p, method="inverted_cdf"
    )
    return float(v) if np.isfinite(v) else None


def main():
    cv2.setNumThreads(1)
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "terminal-schema.sha256"], cwd=ROOT, check=True
    )
    design = read(ROOT / "design.json")
    check(
        all(
            any(
                (ROOT / "cases" / (s["clip_id"] + "-" + a) / m).exists()
                for m in ("finished.txt", "failed.txt")
            )
            for s in design["clips"]
            for a in ARMS
        ),
        "all 20 terminal markers required",
    )
    cases = {}
    failures = {}
    pairs = {}
    delta = {}
    for spec in design["clips"]:
        cid = spec["clip_id"]
        states = {}
        baseline = prior.baseline(spec)
        axis = native.projection(
            baseline["time"], baseline["pos"], baseline["quat"], spec["signal_s"]
        )
        for arm in ARMS:
            try:
                row, st = trial(spec, arm)
                row["consumer"] = callback_copies(spec, arm, st)
                row["max_forward_m"] = native.excursion(
                    st, spec["signal_s"], axis, st["used"]
                )["max_forward_m"]
                row["excess_vs_event_clock_m"] = (
                    row["max_forward_m"]
                    - native.excursion(baseline, spec["signal_s"], axis, None)[
                        "max_forward_m"
                    ]
                )
                row["oracle_prefix"] = prior.shared(st, baseline, np.inf)[
                    "native_equal"
                ]
                states[arm] = st
                cases[cid + "/" + arm] = row
            except Exception as e:
                failures[cid + "/" + arm] = f"{type(e).__name__}: {e}"
        for a, b in itertools.combinations(states, 2):
            pairs[cid + "/" + a + "/" + b] = prior.shared(
                states[a],
                states[b],
                spec["signal_s"] if a.endswith("go") != b.endswith("go") else np.inf,
            )
        audit = cases.get(cid + "/auditstop")
        eager = cases.get(cid + "/eagerstop")
        if audit and eager and audit["terminal"] and eager["terminal"]:
            a, e = audit["terminal"], eager["terminal"]
            delta[cid] = dict(
                partial_red_count=spec["assigned_red_subframes"],
                same_frame_id=a["frame"] == e["frame"],
                same_payload=a["payload_sha"] == e["payload_sha"],
                same_raw=a["raw_sha"] == e["raw_sha"],
                frame_ids=[a["frame"], e["frame"]],
                gain_native_ms=a["native_event_ms"] - e["native_event_ms"],
                gain_host_interval_ms=[
                    a["host_event_interval_ms"][0] - e["host_event_interval_ms"][1],
                    a["host_event_interval_ms"][1] - e["host_event_interval_ms"][0],
                ],
                saved_forward_cm=100
                * (audit["max_forward_m"] - eager["max_forward_m"]),
            )
    summary = {}
    for m in METHODS:
        ca = [r for r in cases.values() if r["arm"].startswith(m)]
        fs = [f for r in ca for f in r["frames"]]
        absent = 1020 - len(fs)
        ages = [f["observed_age_ms"] for f in fs] + [None] * absent
        sched = [f["scheduled_age_ms"] for f in fs] + [None] * absent
        within = sum(v is not None and v <= PERIOD for v in ages)
        ts = [
            cases.get(s["clip_id"] + "/" + m + "stop", {}).get("terminal")
            for s in design["clips"]
        ]
        gos = [r for r in ca if r["arm"].endswith("go")]
        row = dict(
            planned_centers=1020,
            verified_cases=len(ca),
            acked=sum(v is not None for v in ages),
            within_period=within,
            rate_in_period=within / 1020,
            p95_all_observed_ms=quantile(ages),
            p95_all_scheduled_ms=quantile(sched),
            p95_acknowledged_ms=quantile([v for v in ages if v is not None]),
            p95_stop_event_host_bracket_ms=[
                quantile([t["host_event_interval_ms"][i] if t else None for t in ts])
                for i in (0, 1)
            ],
            p95_stop_event_native_ms=quantile(
                [t["native_event_ms"] if t else None for t in ts]
            ),
            p95_stop_frame_center_ms=quantile(
                [t["host_center_ms"] if t else None for t in ts]
            ),
            verified_pure_go_frames=sum(len(r["frames"]) for r in gos),
            false_go_frames=sum(len(r["stops"]) for r in gos),
            verified_first_stops=sum(t is not None for t in ts),
            all_false_len=sum(len(r["false_frames"]) for r in ca),
            stream_gate=within >= 1010
            and quantile(ages) is not None
            and quantile(ages) <= PERIOD,
            poll_during_audit=sum(bool(f["poll_before_audit_finished"]) for f in fs),
            ack_during_audit=sum(bool(f["ack_before_audit_finished"]) for f in fs),
            all_20ms_motor_ticks=sum(r["consumer"]["poll_ticks"] for r in ca),
        )
        for k in (
            "ready_to_publish_ms",
            "completion_to_publish_ms",
            "publish_to_delivery_ms",
            "audit_ms",
            "publish_to_poll_ms",
            "ack_to_copy_ms",
        ):
            v = [f[k] for f in fs if f[k] is not None]
            row[k] = [quantile(v, 0.5), quantile(v, 0.95), max(v, default=None)]
        for k in ("fps_centers", "rtf", "ack_fps"):
            v = [r[k] for r in ca if r[k] is not None]
            row[k] = [min(v, default=None), max(v, default=None)]
        row["max_published_pending_audit"] = max(
            (r["queue"]["max_published_pending_audit"] for r in ca), default=None
        )
        row["min_end_of_physics_after_last_audit_ms"] = min(
            (r["queue"]["final_host_minus_last_audit_ms"] for r in ca), default=None
        )
        row["completed_archived_frames"] = sum(
            r["queue"]["completed_audits"] for r in ca
        )
        summary[m] = row
    pass_prefix = (
        len(pairs) == 30
        and all(z["native_equal"] and z["pixel_equal"] for z in pairs.values())
        and all(r["oracle_prefix"] for r in cases.values())
    )
    pass_payload = len(delta) == 5 and all(
        z["same_frame_id"] and z["same_payload"] and z["same_raw"]
        for z in delta.values()
    )
    out = dict(
        assignments=20,
        verified=len(cases),
        failures=failures,
        prefix_gate=pass_prefix,
        classified_payload_pairs_identical=pass_payload,
        summary=summary,
        criteria_eager=(
            not failures
            and pass_prefix
            and pass_payload
            and summary["eager"]["stream_gate"]
            and summary["eager"]["verified_first_stops"] == 5
            and summary["eager"]["all_false_len"] == 0
            and summary["audit"]["verified_first_stops"] == 5
            and summary["audit"]["all_false_len"] == 0
            and summary["eager"]["acked"] == 1020
            and summary["eager"]["completed_archived_frames"] == 1020
        ),
        fewer_late_centers=summary["eager"]["within_period"]
        > summary["audit"]["within_period"],
        physical_contrasts=delta,
        case_comparisons=pairs,
        cases=cases,
    )
    (ROOT / "independent-result.json").write_text(
        json.dumps(
            out,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
        + "\n"
    )
    print(len(cases), "of 20 verified", failures)


if __name__ == "__main__":
    main()
