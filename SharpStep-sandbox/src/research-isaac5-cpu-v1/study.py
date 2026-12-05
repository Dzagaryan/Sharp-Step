"""Acquire, verify, and atomically publish paired Go2 Isaac 5.1 CPU episodes."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAND = HERE.parents[1]
AXES = {"lateral": 1, "braking": 0, "turn": 2}
COMMON = {
    "time_s",
    "body_command_issued_s",
    "body_command_policy_use_s",
    "body_command_available_s",
    "joint_target_issued_s",
    "joint_target_applied_s",
    "joint_target_available_s",
    "first_imu_sample_after_application_s",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pair(series, meta, spec):
    seed = spec["seed"]
    t, issued = series["time_s"], series["body_command_issued_s"]
    imu_dt, control_dt = meta["sample_dt_s"], meta["controller_dt_s"]
    assert np.isclose(imu_dt, 0.005) and np.isclose(control_dt, 0.02)
    np.testing.assert_allclose(np.diff(t), imu_dt, atol=1e-11)
    np.testing.assert_allclose(np.diff(issued), control_dt, atol=1e-11)
    np.testing.assert_array_equal(series["joint_target_issued_s"], issued)
    np.testing.assert_array_equal(series["joint_target_applied_s"], issued)
    np.testing.assert_array_equal(series["body_command_policy_use_s"], issued)
    np.testing.assert_allclose(series["first_imu_sample_after_application_s"], issued + imu_dt, atol=1e-11)
    delay_s = meta["command_clock"]["observer_transport_delay_ms"] / 1000
    for field in ("joint_target_available_s", "body_command_available_s"):
        np.testing.assert_allclose(series[field], issued + delay_s, atol=1e-11)
        assert np.all(series[field] >= issued)
    at = np.searchsorted(issued, t - 1e-10, side="right") - 1
    assert np.all(at >= 0)
    np.testing.assert_array_equal(series["joint_target_rad"], series["joint_target_issued_rad"][:, at])
    assert all(np.isfinite(v).all() for v in series.values())
    prefix = t < spec["onset_s"] - 1e-10
    assert np.any(prefix) and t[-1] > spec["onset_s"] + 1.0
    prefix_max = {}
    for key, data in series.items():
        if key in COMMON:
            continue
        assert data.shape[0] == 2
        mask = (
            (issued < spec["onset_s"] - 1e-10)
            if key in {"body_command_m_s_rad_s", "joint_target_issued_rad"}
            else prefix
        )
        v = float(np.max(np.abs(data[0, mask] - data[1, mask])))
        prefix_max[key] = v
        if v != 0:
            raise ValueError(f"Seed {seed}: unequal physical or input prefix {key} (max {v})")
    command = series["body_command_m_s_rad_s"]
    differing = np.flatnonzero(np.any(command[0] != command[1], axis=1))
    assert len(differing) and np.isclose(issued[differing[0]], spec["onset_s"])
    channel = AXES[spec["maneuver"]]
    assert np.all(command[0, :, channel] == command[0, 0, channel])
    assert np.isclose(command[1, -1, channel], spec["amplitude"])
    np.testing.assert_array_equal(
        np.delete(command[0], channel, axis=1), np.delete(command[1], channel, axis=1)
    )
    p = series["camera_position_m"]
    np.testing.assert_allclose(np.linalg.norm(series["camera_orientation_wxyz"], axis=-1), 1.0, atol=2e-6)
    max_diverge = float(np.linalg.norm(p[1] - p[0], axis=-1).max())
    if max_diverge < 0.01:
        raise ValueError("Branches did not diverge physically after the fork.")
    opt_idx = np.flatnonzero(prefix)[-1]
    return {
        "seed": seed,
        "surface": spec["surface"],
        "maneuver": spec["maneuver"],
        "fork_s": spec["onset_s"],
        "order": recording_order(seed),
        "prefix_physics_samples": int(prefix.sum()),
        "prefix_max_absolute_difference": prefix_max,
        "physics_samples_per_branch": len(t),
        "command_events_per_branch": len(issued),
        "contacts_N_last_sample_before_fork": series["contacts_n"][0, opt_idx].tolist(),
        "applied_joint_verified": True,
        "observer_delay_s": delay_s,
        "max_camera_position_separation_m": max_diverge,
        "net_xy_distance_m": np.linalg.norm(p[:, -1, :2] - p[:, 0, :2], axis=-1).tolist(),
        "resets": 0,
    }


def recording_order(seed):
    order = ["steady", "change"]
    random.Random(seed).shuffle(order)
    return order


def merge(spec, cache, out):
    branches = [cache / f"{spec['seed']}-{branch}" for branch in ("steady", "change")]
    metadata = [json.loads((folder / "metadata.json").read_text()) for folder in branches]
    merged = {}
    with (
        np.load(branches[0] / "trajectory.npz", allow_pickle=False) as a,
        np.load(branches[1] / "trajectory.npz", allow_pickle=False) as b,
    ):
        assert sorted(a.files) == sorted(b.files)
        for key in a.files:
            if key in COMMON:
                np.testing.assert_array_equal(a[key], b[key])
                merged[key] = a[key]
            else:
                merged[key] = np.concatenate((a[key], b[key]), axis=0)
    meta = metadata[0]
    for key in (
        "joint_names",
        "foot_names",
        "surface",
        "policy_inputs",
        "seed",
        "camera_offset_m",
        "provenance",
    ):
        assert meta[key] == metadata[1][key], key
    meta["runs"] = [m["runs"][0] for m in metadata]
    meta["fork_s"] = spec["onset_s"]
    meta["control_state"] = {
        "joint_target_rad": "processed target observed after physics in robot joint order",
        "foot_position_b_m": "foot link origin relative to base in base frame",
    }
    meta["calibration"] = {
        "camera_pose": "base aligned, x forward, y left, z up, offset from base link in base coordinates in metres",
        "imu": "at base, gyro then proper acceleration in body axes",
        "target_frame": "image model selected explicitly in subsequent renderer",
        "contacts_n": "magnitude of net normal contact force per foot",
    }
    audit = check_pair(merged, meta, spec)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        pair_root = Path(staging) / "new"
        target = pair_root / "data"
        target.mkdir(parents=True)
        np.savez_compressed(target / "trajectories.npz", **merged)
        (target / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        (pair_root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        (pair_root / "SHA256SUMS").write_text(
            "".join(
                sha(pair_root / name) + "  " + name + "\n"
                for name in ("data/metadata.json", "data/trajectories.npz", "audit.json")
            )
        )
        pair_root.rename(out / f"exposure-restoration-state-{spec['surface']}-{spec['seed']}")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=HERE / "design.json")
    parser.add_argument("--output", type=Path, default=HERE / "recordings")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    args.design = args.design.resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    design = json.loads(args.design.read_text())
    specs = design["pairs"]
    if len({r["seed"] for r in specs}) != len(specs):
        parser.error("Duplicate seed in design.")
    if args.seeds:
        if set(args.seeds) - {r["seed"] for r in specs}:
            parser.error("Requested seed missing from design")
        specs = [s for s in specs if s["seed"] in args.seeds]
    for spec in specs:
        seed = spec["seed"]
        path = args.output / f"exposure-restoration-state-{spec['surface']}-{seed}"
        if path.exists():
            subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=path, check=True)
            provenance = json.loads((path / "data/metadata.json").read_text())["provenance"]
            if provenance["design_sha256"] != sha(args.design) or provenance["recorder_sha256"] != sha(
                HERE / "record.py"
            ):
                raise ValueError("Output belongs to different recording code or design")
            continue
        for branch in recording_order(seed):
            part = args.scratch / f"{seed}-{branch}"
            if part.exists():
                m = json.loads((part / "metadata.json").read_text())
                if m["provenance"]["recorder_sha256"] != sha(HERE / "record.py") or m["provenance"][
                    "design_sha256"
                ] != sha(args.design):
                    raise ValueError(
                        "Different recording code/design in scratch; use a fresh scratch directory"
                    )
                continue
            env = os.environ | {
                "OMP_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
                "WARP_CACHE_PATH": str(args.scratch / "warp"),
                "XDG_CACHE_HOME": str(args.scratch / "cache"),
                "XDG_CONFIG_HOME": str(args.scratch / "config"),
                "XDG_DATA_HOME": str(args.scratch / "data"),
                "XDG_STATE_HOME": str(args.scratch / "state"),
            }
            with (args.scratch / f"{seed}-{branch}.log").open("w") as log:
                result = subprocess.run(
                    [
                        str(args.python),
                        "-B",
                        "-u",
                        str(HERE / "record.py"),
                        "--seed",
                        str(seed),
                        "--design",
                        str(args.design),
                        "--branch",
                        branch,
                        "--output",
                        str(part),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=args.scratch,
                    timeout=150,
                    check=False,
                )
            if result.returncode or not (part / "metadata.json").is_file():
                raise RuntimeError(f"Recording did not complete, see {log.name}")
        audit = merge(spec, args.scratch, args.output)
        print(f"Published {path}: exact {audit['prefix_physics_samples']} sample prefix", flush=True)


if __name__ == "__main__":
    main()
