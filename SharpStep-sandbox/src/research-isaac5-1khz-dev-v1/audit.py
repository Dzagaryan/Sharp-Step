"""Verify and publish a pair of native 1 kHz Go2 trajectories and quantify the integration-domain change."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "research-isaac5-cpu-v1"
STATIC = {
    "time_s",
    "body_command_issued_s",
    "body_command_policy_use_s",
    "body_command_available_s",
    "joint_target_issued_s",
    "joint_target_applied_s",
    "joint_target_available_s",
    "first_imu_sample_after_application_s",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    m = [json.loads((args.parts / b / "metadata.json").read_text()) for b in ("steady", "change")]
    meta = m[0]
    assert m[0]["provenance"] == m[1]["provenance"]
    assert meta["provenance"]["time_step_adapter_sha256"] == digest(HERE / "record_native.py")
    assert meta["provenance"]["recorder_sha256"] == digest(BASE / "record.py")
    meta["runs"] = [b["runs"][0] for b in m]
    meta["fork_s"] = meta["runs"][1]["fork_s"]
    meta["control_state"] = {
        "joint_target_rad": "processed target observed after physics",
        "foot_position_b_m": "foot origins relative to base, base axes",
    }
    f = {}
    with (
        np.load(args.parts / "steady/trajectory.npz") as a,
        np.load(args.parts / "change/trajectory.npz") as b,
    ):
        assert sorted(a.files) == sorted(b.files)
        for k in a.files:
            if k in STATIC:
                np.testing.assert_array_equal(a[k], b[k])
                f[k] = a[k]
            else:
                f[k] = np.concatenate((a[k], b[k]), axis=0)
    time, cmd = f["time_s"], f["body_command_issued_s"]
    assert len(time) == 5001 and len(cmd) == 251
    np.testing.assert_allclose(np.diff(time), 0.001, atol=1e-12)
    np.testing.assert_allclose(np.diff(cmd), 0.020, atol=1e-12)
    for k in (
        "body_command_policy_use_s",
        "joint_target_issued_s",
        "joint_target_applied_s",
        "body_command_available_s",
        "joint_target_available_s",
    ):
        np.testing.assert_array_equal(cmd, f[k])
    np.testing.assert_allclose(f["first_imu_sample_after_application_s"] - cmd, 0.001, atol=1e-12)
    take = np.searchsorted(cmd, time - 1e-10, side="right") - 1
    assert (take >= 0).all()
    np.testing.assert_array_equal(f["joint_target_rad"], f["joint_target_issued_rad"][:, take])
    for k, v in f.items():
        assert np.isfinite(v).all(), k
        if k in STATIC:
            continue
        clock = cmd if k in ("body_command_m_s_rad_s", "joint_target_issued_rad") else time
        mask = clock < meta["fork_s"] - 1e-10
        np.testing.assert_array_equal(v[0, mask], v[1, mask])
    perturb = np.flatnonzero(
        np.any(f["body_command_m_s_rad_s"][0] != f["body_command_m_s_rad_s"][1], axis=-1)
    )
    assert np.isclose(cmd[perturb[0]], meta["fork_s"])
    # Distinguish a live IMU producing native 1 ms readings from replicated or linearly interpolated 5 ms values.
    checks = []
    baseline = BASE / "recordings" / "exposure-restoration-state-flat-218301" / "data" / "trajectories.npz"
    with np.load(baseline) as older:
        ti = np.arange(0, len(time), 5)
        np.testing.assert_allclose(older["time_s"][: len(ti)], time[ti], atol=1e-12)
        for i in range(2):
            rate = f["imu"][i, :, :3]
            synthetic = np.column_stack([np.interp(time, time[ti], x[ti]) for x in rate.T])
            differ = np.linalg.norm(rate - synthetic, axis=1)
            inter = np.arange(len(rate)) % 5 != 0
            rate_change = np.linalg.norm(np.diff(rate, axis=0), axis=1)
            changed = int(np.count_nonzero(rate_change > 1e-6))
            median = float(np.median(differ[inter]))
            assert changed > 0.95 * len(rate_change) and median > 1e-5
            discrepancy = np.linalg.norm(
                f["camera_position_m"][i, ti] - older["camera_position_m"][i, : len(ti)], axis=1
            )
            checks.append(
                {
                    "branch": meta["runs"][i]["branch"],
                    "gyro_changed_1ms_steps_of_5000": changed,
                    "median_gyro_difference_from_200Hz_linear_upsampling_rad_s": median,
                    "median_camera_position_difference_vs_separate_200Hz_physics_m": float(
                        np.median(discrepancy)
                    ),
                    "p95_camera_position_difference_vs_separate_200Hz_physics_m": float(
                        np.quantile(discrepancy, 0.95)
                    ),
                }
            )
    summary = {
        "seed": meta["seed"],
        "surface": meta["surface"],
        "native_physics_and_imu_hz": 1000,
        "command_hz": 50,
        "physics_samples_per_branch": len(time),
        "issued_joint_events_per_branch": len(cmd),
        "past_prefix_samples": int((time < meta["fork_s"] - 1e-10).sum()),
        "fork_s": meta["fork_s"],
        "branches": checks,
        "scope": "Timing and data-quality development pilot; numerical integration step also changes dynamics. Subsample the same 1 kHz trajectory for comparisons of observer rates.",
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        case = Path(stage) / "case"
        (case / "data").mkdir(parents=True)
        np.savez_compressed(case / "data/trajectories.npz", **f)
        (case / "data/metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        (case / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        (case / "SHA256SUMS").write_text(
            "".join(
                digest(case / n) + "  " + n + "\n"
                for n in ("data/metadata.json", "data/trajectories.npz", "audit.json")
            )
        )
        case.rename(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
