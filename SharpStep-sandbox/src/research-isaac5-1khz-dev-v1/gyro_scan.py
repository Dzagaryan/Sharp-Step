"""Causal rotational motion estimator on the same native 1 kHz Go2 pair at four observer rates."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent


def integrate(start, stop, measured, gyro, last):
    # The interpolation has only data delivered by the decision time. Outside that range np.interp
    # holds the newest delivered rate constant, including in the missing tail of the exposure.
    observed = measured[: last + 1]
    n = round((stop - start) * 1000)
    dt = (stop - start) / n
    query = start + (np.arange(n) + 0.5) * dt
    rates = np.column_stack([np.interp(query, observed, col[: last + 1]) for col in gyro.T])
    increments = Rotation.from_rotvec(rates * dt)
    pose = Rotation.identity()
    for r in increments:
        pose = pose * r
    return pose


def measure(source):
    starts = 0.8 + np.arange(120) / 30
    ends = starts + 0.030
    rows = []
    with np.load(source, allow_pickle=False) as d:
        time = d["time_s"]
        for i, branch in enumerate(("steady", "change")):
            quat = d["camera_orientation_wxyz"][i]
            poses = Slerp(time, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))
            actual = poses(starts).inv() * poses(ends)
            for hz in (10, 50, 200, 1000):
                every = 1000 // hz
                measured, gyro = time[::every], d["imu"][i, ::every, :3]
                for transport_ms in (0, 20):
                    arrivals = measured + transport_ms * 0.001
                    for policy in ("immediate", "wait_25", "wait_packet"):
                        errors, waits, compute, ages = [], [], [], []
                        for k, (start, end) in enumerate(zip(starts, ends)):
                            next_idx = np.searchsorted(measured, end - 1e-10)
                            packet_ready = max(end, float(arrivals[next_idx]))
                            if policy == "immediate":
                                decision = end
                            elif policy == "wait_25":
                                decision = min(packet_ready, end + 0.025)
                            else:
                                decision = packet_ready
                            last = np.searchsorted(arrivals, decision + 1e-10, side="right") - 1
                            assert last >= 0 and arrivals[last] <= decision + 1e-10
                            began = perf_counter_ns()
                            estimate = integrate(start, end, measured, gyro, last)
                            compute.append((perf_counter_ns() - began) / 1e6)
                            errors.append(np.rad2deg((actual[k].inv() * estimate).magnitude()))
                            waits.append((decision - end) * 1000)
                            ages.append((end - measured[last]) * 1000)
                        rows.append(
                            {
                                "branch": branch,
                                "hz": hz,
                                "imu_transport_ms": transport_ms,
                                "policy": policy,
                                "angle_rmse_deg": float(np.sqrt(np.mean(np.square(errors)))),
                                "p95_geodesic_error_deg": float(np.quantile(errors, 0.95)),
                                "p95_wait_ms": float(np.quantile(waits, 0.95)),
                                "p95_reference_cpu_compute_ms": float(np.quantile(compute, 0.95)),
                                "p95_wait_plus_compute_ms": float(np.quantile(np.add(waits, compute), 0.95)),
                            }
                        )
    return {
        "description": "Rotation over 30 ms scan measured as camera-trajectory geodesic error. Same 120 synthetic frame windows per branch; 1 kHz native physics/IMU. Piecewise-linear reconstruction over delivered body-gyro rates, last-value hold for missing times and 1 ms midpoint integration on SO(3). Readiness equals scan end. Modeled observer transport and wait, separately measured host SciPy computation (single process, experimental CPU timing), no image-network inference or physical-camera latency. One seed.",
        "clock": "Simulator seconds since warmup; starts 0.8 + k/30; end = start + 30 ms",
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=HERE / "recordings/exposure-restoration-state-flat-218301/data/trajectories.npz",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(measure(args.source), indent=2) + "\n")
