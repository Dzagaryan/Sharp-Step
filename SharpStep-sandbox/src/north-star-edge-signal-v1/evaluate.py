from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from edge import EdgeSignal
from shared import ROOT, LIVE, OFF, LampWorld, read, write, acquire, sha
from heads import LiveHead

D = read(LIVE / "design.json")


def route_eval(spec):
    ids = [a for a in D["order"] if a[0] == spec["clip_id"]]
    threshold = read(ROOT / "threshold.json")["threshold"]
    cache = {}
    results = {}
    world = LampWorld(spec["scene_seed"], "go", spec["signal_s"])
    for assignment in ids:
        route, branch, arm, stimulus = assignment
        name = "-".join(assignment)
        case = LIVE / "cases" / name
        cam = read(case / "vision/camera.json")
        ctrl = read(case / "controller.json")
        rows = cam["frames"]
        stop = ctrl["actual_stop_write"]
        cutoff = float(stop["native_s"]) if stop else np.inf
        indices = [i for i, r in enumerate(rows) if r["close_s"] <= cutoff + 1e-10]
        old_first = stop["frame_id"] if stop else None
        with (
            np.load(case / "vision/camera.npz") as f,
            np.load(case / "physics/trajectory.npz") as physics,
        ):
            raw = f["raw_rgb"]
            enh = f["enhanced_rgb"]
            t = physics["time_s"]
            xyz = physics["camera_position_m"][0]
            orientation = physics["camera_orientation_wxyz"][0]
            slerp = Slerp(t, Rotation.from_quat(orientation[:, [1, 2, 3, 0]]))
            imu, joints, force = [
                physics[k][0] for k in ("imu", "joints", "contacts_n")
            ]
        recorded = EdgeSignal(threshold)
        green = EdgeSignal(threshold)
        pos = []
        neg = []
        clean_prefix = 0
        computed = 0
        new_raw = []
        runtime = []
        ref_ready = 0
        with tempfile.TemporaryDirectory() as d:
            head = LiveHead(
                d,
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

            def choose(lock):
                i = len(head.plan)
                return rows[i]["exposure_ms"], cam["preparations"][str(i)]["selection"]

            head.choose = choose
            for k, tm in enumerate(t):
                head.telemetry(
                    tm, imu[k, :3], imu[k, 3:], joints[k, :12], joints[k, 12:], force[k]
                )
                old = len(head.plan)
                head.prepare_exposures(tm)
                for i in range(old, len(head.plan)):
                    if i not in indices:
                        continue
                    r = rows[i]
                    ms = r["exposure_ms"]
                    c = r["center_s"]
                    times = c + OFF * (ms / 1000)
                    assert head.plan[i]["exposure_ms"] == ms
                    red = bool(stimulus == "stop" and times[-1] >= spec["signal_s"])
                    if red or i == 54:
                        ps = np.stack([np.interp(times, t, v) for v in xyz.T], axis=1)
                        rs = slerp(times).as_matrix()
                        key = (i, ms, sha(ps), sha(rs))
                        if key not in cache:
                            cache[key] = acquire(
                                world, spec["scene_seed"], i, ms, times, ps, rs
                            )
                        green_raw = cache[key]
                        if red:
                            computed += 1
                        else:
                            assert np.array_equal(green_raw, raw[i])
                    else:
                        # Before the change both sisters literally have the same radiance and noise.
                        green_raw = raw[i]
                    other = head.restored_image(
                        dict(index=i, center=c, raw=green_raw, cutoff=r["close_s"]),
                        None,
                    )
                    if not red:
                        assert np.array_equal(other, enh[i])
                        clean_prefix += 1
                    assert (
                        sha(enh[i]) == r["enhanced_sha"] and sha(raw[i]) == r["raw_sha"]
                    )
                    start = time.perf_counter()
                    v = recorded(enh[i])
                    duration = time.perf_counter() - start
                    w = green(other)
                    assert v["base"] == r["decision"]
                    pos.append(
                        dict(
                            i=i,
                            red=red,
                            original=v["base"],
                            new=v["decision"],
                            score=v["score"],
                            anchor=v["anchor_frame"],
                        )
                    )
                    neg.append(
                        dict(
                            i=i,
                            original=w["base"],
                            new=w["decision"],
                            score=w["score"],
                            anchor=w["anchor_frame"],
                        )
                    )
                    runtime.append(duration * 1000)
                if len(head.plan) > indices[-1]:
                    break
        assert [v["i"] for v in pos] == indices and [v["i"] for v in neg] == indices
        first = lambda vals, field: next(
            (x["i"] for x in vals if x[field] == "stop"), None
        )
        new = first(pos, "new")
        alt = first(neg, "new")
        assert first(pos, "original") == old_first
        term = min([k for k in (old_first, new, alt, indices[-1]) if k is not None])
        pos_trigger = next((r for r in pos if r["i"] == new), None)
        neg_trigger = next((r for r in neg if r["i"] == alt), None)
        live_early = bool(pos_trigger and not pos_trigger["red"])
        results[name] = dict(
            assignment=assignment,
            recorded_input_frames=len(indices),
            paired_causal_frames=term + 1,
            matched_green_prefix_sha_count=clean_prefix,
            matched_go_new_optical_exposures=computed,
            first_baseline=old_first,
            first_new=new,
            first_new_within_action_prefix=new
            if new is not None and new <= term
            else None,
            first_green_false=alt,
            first_green_false_in_action_prefix=alt
            if alt is not None and alt <= term
            else None,
            early_new_before_light=live_early,
            recorded_trigger=pos_trigger,
            negative_trigger=neg_trigger,
            ms_cpu_recorded=runtime,
            frames_recorded=pos,
            frames_green=neg,
        )
    return results


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "eval-freeze.sha256"], cwd=ROOT, check=True
    )
    assert (ROOT / "threshold.json").is_file()
    rows = {}
    with ProcessPoolExecutor(max_workers=2) as p:
        for r in p.map(route_eval, D["clips"]):
            rows.update(r)
    assert len(rows) == 60
    positives = [r for r in rows.values() if r["assignment"][-1] == "stop"]
    true_go = [r for r in rows.values() if r["assignment"][-1] == "go"]
    old = [r for r in positives if r["first_baseline"] is not None]
    preserved = sum(
        r["first_new"] is not None
        and r["first_new"] <= r["first_baseline"]
        and not r["early_new_before_light"]
        for r in old
    )
    rescue = [
        r["assignment"][2]
        for r in positives
        if r["first_baseline"] is None
        and r["first_new_within_action_prefix"] is not None
        and not r["early_new_before_light"]
    ]
    held = [
        r["assignment"] for r in rows.values() if r["first_green_false"] is not None
    ]
    false_actual = [r["assignment"] for r in true_go if r["first_new"] is not None]
    early = [r["assignment"] for r in positives if r["early_new_before_light"]]
    out = dict(
        registered=54,
        known_routes=9,
        original_detected=len(old),
        prior_detections_preserved=preserved,
        causal_detected=sum(
            r["first_new_within_action_prefix"] is not None
            and not r["early_new_before_light"]
            for r in positives
        ),
        rescued_arms=rescue,
        early_false=early,
        matched_negative_false=held,
        actual_go_false=false_actual,
        actual_go_frames=sum(r["recorded_input_frames"] for r in true_go),
        causal_matched_frames=sum(r["paired_causal_frames"] for r in positives),
        negative_optical_horizon_frames=sum(
            r["recorded_input_frames"] for r in positives
        ),
        all_wall_time_excluded=True,
        go_for_new_engineering_pair={"S", "C"}.issubset(set(rescue))
        and preserved == 48
        and not held
        and not early
        and not false_actual,
    )
    write(ROOT / "evaluation-summary.json", out)
    write(ROOT / "evaluation.json", rows)
    print(out, flush=True)


if __name__ == "__main__":
    main()
