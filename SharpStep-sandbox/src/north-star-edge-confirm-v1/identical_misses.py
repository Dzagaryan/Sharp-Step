"""Pixel-only identifiability on every fresh simultaneous STOP miss; retain all centers by deadline."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())


def byte_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def pair(route, branch, arm, deadline):
    src = ROOT / "cases"
    locations = [src / f"{route}-{branch}-{arm}-{label}" for label in ("stop", "go")]
    paths = ("physics/trajectory.npz", "body-truth.npz", "actual-actions.npz")
    expected = [
        (
            "time_s",
            "camera_position_m",
            "camera_orientation_wxyz",
            "imu",
            "joints",
            "contacts_n",
            "joint_target_rad",
        ),
        ("time_s", "root_pos_w", "root_quat_wxyz", "lin_vel_w"),
        ("applied_s", "raw_actor_12", "command_body_3", "processed_joint_targets_12"),
    ]
    states = {}
    for path, fields in zip(paths, expected, strict=True):
        with np.load(locations[0] / path) as u, np.load(locations[1] / path) as v:
            for field in fields:
                a, b = u[field], v[field]
                states[path + "/" + field] = dict(
                    identical=bool(np.array_equal(a, b)),
                    sha_stop=byte_sha(a),
                    sha_go=byte_sha(b),
                )
    rows = [read(d / "vision/camera.json")["frames"] for d in locations]
    assert len(rows[0]) == len(rows[1]) == 102
    masks = []
    if deadline is not None:
        observed = [
            [
                i
                for i, r in enumerate(side)
                if r["ack_native_s"] is not None
                and r["ack_native_s"] <= deadline + 1e-9
            ]
            for side in rows
        ]
        masks.append(
            (
                "all_physically_closed_by_deadline",
                [
                    i
                    for i, r in enumerate(rows[0])
                    if r["complete_native_s"] <= deadline + 1e-9
                ],
            )
        )
        masks.append(
            (
                "confirmed_on_both_recorded_motors_by_deadline",
                sorted(set(observed[0]) & set(observed[1])),
            )
        )
        masks.append(
            (
                "confirmed_on_either_recorded_motor_by_deadline",
                sorted(set(observed[0]) | set(observed[1])),
            )
        )
    masks.append(("full_horizon", list(range(102))))
    out = {}
    with (
        np.load(locations[0] / "vision/camera.npz") as x,
        np.load(locations[1] / "vision/camera.npz") as y,
    ):
        for field in ("raw_rgb", "enhanced_rgb"):
            a, b = x[field], y[field]
            changed = np.array(
                [
                    np.count_nonzero(np.any(u != v, axis=2))
                    for u, v in zip(a, b, strict=True)
                ]
            )
            details = {}
            for name, ids in masks:
                diff = [i for i in ids if changed[i]]
                details[name] = dict(
                    frames=len(ids),
                    frame_ids=ids,
                    all_bytes_identical=not diff,
                    distinct_frames=diff,
                    total_unequal_rgb_pixels=int(changed[ids].sum()),
                    stop_sha=byte_sha(a[ids]),
                    go_sha=byte_sha(b[ids]),
                )
            diff = np.flatnonzero(changed)
            first = None
            if len(diff):
                i = int(diff[0])
                u, v = rows[0][i], rows[1][i]
                first = dict(
                    frame=i,
                    different_pixels=int(changed[i]),
                    center_s=u["center_s"],
                    exposure_ms=u["exposure_ms"],
                    closed_s=u["complete_native_s"],
                    real_motor_ack_native_s=[u["ack_native_s"], v["ack_native_s"]],
                    real_motor_ack_tick=[
                        round(r["ack_native_s"] * 50)
                        if r["ack_native_s"] is not None
                        else None
                        for r in (u, v)
                    ],
                )
            out[field] = dict(first_different=first, horizons=details)
    return dict(
        all_held_physical_states_identical=all(v["identical"] for v in states.values()),
        physics=states,
        pixels=out,
    )


def main():
    x = read(ROOT / "independent-complete-cases.json")
    design = read(ROOT / "design.json")
    out = {}
    for group in x["routes"]:
        if group["route"] == design["development_anchor"]:
            continue
        z = group["outcomes"]
        if z["S/stop"]["first"] is not None or z["E/stop"]["first"] is not None:
            continue
        route, branch = group["route"], group["branch"]
        rr = group["intervention_calibration"]
        fail = next(
            (
                i
                for i, q in enumerate(rr[:-1])
                if q["advance_m"] - rr[0]["advance_m"] > 0.05 + 1e-9
            ),
            len(rr) - 1,
        )
        tick = rr[fail - 1]["tick"] if group["omit_positive"] else None
        deadline = tick / 50 if tick is not None else None
        out[route] = dict(
            branch=branch,
            last_safe_tick=tick,
            deadline_native_s=deadline,
            positive_omit=group["omit_positive"],
            tests={a: pair(route, branch, a, deadline) for a in ("S", "E")},
        )
    (ROOT / "identical-misses.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
