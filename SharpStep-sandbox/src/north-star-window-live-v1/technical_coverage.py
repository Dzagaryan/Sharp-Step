"""Report controls for all assignments, retaining every missed STOP as a task failure."""

from itertools import combinations
from collections import Counter
import json
from pathlib import Path
import numpy as np
import independent_audit as a

ROOT = Path(__file__).resolve().parent
primary = a.read(ROOT / "independent-audit.json")
cases = {}
states = {}
trials = {}
for assigned in a.D["order"]:
    name = "-".join(assigned)
    route, branch, arm, stim = assigned
    case = ROOT / "cases" / name
    result = primary["cases"][name]
    v = case / "vision"
    cam = a.read(v / "camera.json")
    ctrl = a.read(case / "controller.json")
    rows = cam["frames"]
    spec = next(s for s in a.D["clips"] if s["clip_id"] == route)
    with (
        np.load(case / "physics/trajectory.npz") as f,
        np.load(case / "body-truth.npz") as b,
        np.load(case / "wall-clock.npz") as h,
        np.load(case / "actual-actions.npz") as ac,
    ):
        ts = f["time_s"]
        at = ac["applied_s"]
        host = h["observed_host_monotonic_s"]
        states[name] = dict(
            native=[b["root_pos_w"], b["root_quat_wxyz"], b["lin_vel_w"]]
            + [f[k][0] for k in a.PARAMS],
            ts=ts,
            at=at,
            cmd=ac["command_body_3"],
            actor=ac["raw_actor_12"],
            motor=ac["processed_joint_targets_12"],
            rows=rows,
        )
        if "error" in result:
            assert "len(exposures) == 102" in result["trace"]
            assert len(cam["preparations"]) == len(rows) == 102 and [
                r["frame_id"] for r in rows
            ] == list(range(102))
            assert (
                stim == "stop"
                and ctrl["actual_stop_write"] is None
                and all(r["decision"] != "stop" for r in rows)
            )
            geometry = a.geometry(
                case, ts, f["camera_position_m"][0], f["camera_orientation_wxyz"][0]
            )
            motors = a.motor(
                case, ctrl, a.read(case / "bus.json"), arm, spec, branch, None, rows
            )
            terminal = None
        else:
            geometry = result["geo"]
            motors = result["motor"]
            terminal = result["first_stop"]
        late = [
            i
            for i, r in enumerate(rows)
            if cam["preparations"][str(i)]["host_maps_ready_s"]
            >= np.interp(r["open_s"], ts, host)
        ]
        with np.load(v / "motor-rgb.npz") as payload, np.load(v / "camera.npz") as im:
            arr = im["enhanced_rgb"]
            ids = payload["frame_id"]
            packed = payload["enhanced_rgb"]
            assert len(ids) == sum(r["ack_wall_s"] is not None for r in rows)
            assert np.array_equal(arr[ids], packed)
            assert all(
                a.sha(z) == rows[i]["consumer_rgb_sha256"]
                for i, z in zip(ids, packed, strict=True)
            )
        got = [r["frame_id"] for r in rows if r["decision"] == "stop"]
        if got:
            assert got[0] == terminal
        after = rows[55:]
        cases[name] = dict(
            condition=assigned,
            motor_writes=motors["count"],
            geo=geometry,
            acks=len(ids),
            programmed_frames=len(cam["preparations"]),
            missed_expected_stop=stim == "stop" and terminal is None,
            false_go_stop=stim == "go" and bool(got),
            first_stop=terminal,
            host_late_prepares=late,
            post_signal_decisions=dict(Counter(r["decision"] for r in after)),
            max_post_frame55_associated_px=max(r["associated_panel_px"] for r in after),
            max_post_frame55_red_component_px=max(r["red_component_px"] for r in after),
            shutter_ms=[r["exposure_ms"] for r in rows],
        )
        del arr, packed
prefix = {}
pairs = {}
for spec in a.D["clips"]:
    route = spec["clip_id"]
    family = [n for n in cases if n.startswith(route)]
    ix = states[family[0]]["ts"] <= 1.195 + 1e-9
    ha = {tuple(a.sha(q[ix]) for q in states[n]["native"]) for n in family}
    assert len(ha) == 1
    for branch in a.D["branches"]:
        group = [n for n in family if cases[n]["condition"][1] == branch]
        iz = states[group[0]]["ts"] <= spec["signal_s"] + 1e-9
        m = {tuple(a.sha(q[iz]) for q in states[n]["native"]) for n in group}
        assert len(m) == 1
        prefix[f"{route}/{branch}"] = dict(
            arms=len(group), pre_signal_sha=next(iter(m)), pre_lock_sha=next(iter(ha))
        )
        for x, y in combinations(group, 2):
            u = states[x]
            v = states[y]
            diff = np.flatnonzero(np.any(u["cmd"] != v["cmd"], axis=1))
            cut = u["at"][diff[0]] if len(diff) else u["ts"][-1]
            imsk = u["ts"] <= cut + 1e-9
            amsk = u["at"] < cut - 1e-9
            assert all(
                np.array_equal(a[imsk], b[imsk])
                for a, b in zip(u["native"], v["native"], strict=True)
            )
            assert np.array_equal(
                u["actor"][amsk], v["actor"][amsk]
            ) and np.array_equal(u["motor"][amsk], v["motor"][amsk])
            stim_diff = cases[x]["condition"][-1] != cases[y]["condition"][-1]
            rgb_cut = min(spec["signal_s"], cut) if stim_diff else cut
            compare = [
                (ra, rb)
                for ra, rb in zip(u["rows"], v["rows"], strict=True)
                if ra["exposure_ms"] == rb["exposure_ms"]
                and ra["close_s"] <= rgb_cut + 1e-9
            ]
            assert all(ra["raw_sha"] == rb["raw_sha"] for ra, rb in compare)
            same_post = cases[x]["condition"][2].startswith("R") == cases[y][
                "condition"
            ][2].startswith("R")
            if same_post:
                assert all(
                    ra["enhanced_sha"] == rb["enhanced_sha"] for ra, rb in compare
                )
            pairs[x + "/" + y] = dict(
                state_s=round(float(cut), 8),
                matching_exposure_raw=len(compare),
                matching_same_post_rgb=len(compare) if same_post else 0,
            )
a.write(
    ROOT / "technical-coverage.json",
    dict(
        cases=cases,
        complete_previews=prefix,
        motor_divergence_pairs=pairs,
        first_detector_or_motor_misses=[
            k for k, v in cases.items() if v["missed_expected_stop"]
        ],
        false_go=[k for k, v in cases.items() if v["false_go_stop"]],
    ),
)
print(
    "technical/source audit",
    len(cases),
    "pairs",
    len(pairs),
    "corresponding raw pairs",
    sum(q["matching_exposure_raw"] for q in pairs.values()),
)
