"""Verify command events against the actual action buffers and published IMU clock."""

import argparse
import json
from pathlib import Path

import numpy as np

from sensor_replay import SensorStream


def audit(path):
    meta = json.loads(path.with_name("metadata.json").read_text())
    with np.load(path, allow_pickle=False) as data:
        sample = data["time_s"]
        issues = data["joint_target_issued_s"]
        applied = data["joint_target_applied_s"]
        body = data["body_command_issued_s"]
        first_sample = data["first_imu_sample_after_application_s"]
        delays = {}
        pairs = (("joint_target", "joint_target_issued_rad"), ("body_command", "body_command_m_s_rad_s"))
        for prefix, field in pairs:
            issued, available = data[f"{prefix}_issued_s"], data[f"{prefix}_available_s"]
            np.testing.assert_allclose(np.diff(issued), meta["controller_dt_s"], rtol=0, atol=1e-10)
            expected_transport = meta["command_clock"]["observer_transport_delay_ms"] / 1000
            np.testing.assert_allclose(available - issued, expected_transport, rtol=0, atol=1e-10)
            assert np.all(available >= issued)
            label = np.arange(len(issued), dtype=np.float64)[:, None]
            stream = SensorStream(label, issued, issued, available)
            np.testing.assert_array_equal(stream.history(available[1:] - 1e-6, [0])[:, 0, 0], label[:-1, 0])
            np.testing.assert_array_equal(stream.history(available, [0])[:, 0, 0], label[:, 0])
            assert data[field].shape[:2] == (len(meta["runs"]), len(issued))
            delays[prefix] = float(expected_transport * 1000)
        assert np.all(applied >= issues)
        np.testing.assert_allclose(first_sample - applied, meta["sample_dt_s"], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(data["body_command_policy_use_s"], body)
        actual = np.searchsorted(applied, sample - 1e-10, side="right") - 1
        assert np.all(actual >= 0)
        np.testing.assert_array_equal(data["joint_target_rad"], data["joint_target_issued_rad"][:, actual])
        body_signal = data["body_command_m_s_rad_s"]
        events = []
        for rollout, (run, command) in enumerate(zip(meta["runs"], body_signal, strict=True)):
            for kind, timing in run["maneuver_issued_s"].items():
                channel = 2 if kind == "turn" else 0
                at = np.searchsorted(body, timing - 1e-10)
                assert np.isclose(body[at], timing) and command[at, channel] != command[at - 1, channel]
                events.append({"run": rollout, "maneuver": kind, "issue_s": timing})
    return {"seed": meta["seed"], "rollouts": len(meta["runs"]), "verified_joint_issues": len(issues),
            "first_imu_after_application_ms": 1000 * meta["sample_dt_s"], "modeled_transport_ms": delays,
            "maneuver_events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.recording / "data/trajectories.npz")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['verified_joint_issues']} events per rollout across {result['rollouts']} rollouts")


if __name__ == "__main__":
    main()
