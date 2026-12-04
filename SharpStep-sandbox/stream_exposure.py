"""Run the frozen SharpStep trigger on causally available telemetry."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys

import numpy as np

from evaluate_exposure import DT, EXPOSURE, HISTORY, HORIZON, OFFSETS, PERIOD, blur_cost, forecast
from exposure_novelty import FEASIBLE, digest, source_hashes
from physical_capture_plan import METHODS as CAPTURE_METHODS, check_settings, source_hashes as capture_hashes


METHODS = ("periodic", "gyro_command", "imu_command", "full")
TIME_TOLERANCE_S = 1e-8


def nominal_motion(command: np.ndarray, lever: np.ndarray) -> np.ndarray:
    vx, vy, yaw = command
    times = HORIZON * DT
    theta = yaw * times
    a = times * np.sinc(theta / np.pi)
    b = times * theta / 2 * np.sinc(theta / (2 * np.pi)) ** 2
    nominal = np.zeros((1, len(HORIZON), 6))
    nominal[0, :, 0] = a * vx - b * vy + (np.cos(theta) - 1) * lever[0] - np.sin(theta) * lever[1]
    nominal[0, :, 1] = b * vx + a * vy + np.sin(theta) * lever[0] + (np.cos(theta) - 1) * lever[1]
    nominal[0, :, 5] = theta
    return nominal


def vector(values, size: int, label: str, dtype=float) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return array


class Trigger:
    """Select one exposure per 100 ms slot and reject stale or incomplete telemetry."""

    def __init__(self, frozen_dir: Path, metadata: Path, method: str, min_lead_ms: float = 5.0, *,
                 frames_per_run: int | None = None, interval_guard_ms: float = 0.0,
                 max_sample_age_ms: float = 5.0):
        if method not in CAPTURE_METHODS:
            raise ValueError(f"Unknown schedule {method}")
        if not math.isfinite(min_lead_ms) or min_lead_ms < 5 or min_lead_ms > 45:
            raise ValueError("Minimum lead must be between 5 and 45 ms")
        if frames_per_run is not None and (type(frames_per_run) is not int or frames_per_run < 2):
            raise ValueError("A capture must include at least two frames")
        if not math.isfinite(interval_guard_ms) or not 0 <= interval_guard_ms <= 20:
            raise ValueError("Interval guard must be between 0 and 20 ms")
        if not math.isfinite(max_sample_age_ms) or not 0 < max_sample_age_ms <= 100:
            raise ValueError("Maximum sample age must be positive and at most 100 ms")
        manifest = json.loads((frozen_dir / "frozen.json").read_text(encoding="utf-8"))
        weights = frozen_dir / "models.npz"
        if manifest["sources_sha256"] != source_hashes() or manifest["model_sha256"] != digest(weights):
            raise ValueError("Protocol, code or weights differ from the frozen selection")
        if digest(metadata) not in {row["sha256"]["metadata.json"] for row in manifest["training"]}:
            raise ValueError("Telemetry layout must be taken from the frozen training metadata")
        calibration = json.loads(metadata.read_text(encoding="utf-8"))
        self.joint_names = tuple(calibration["joint_names"])
        self.foot_names = tuple(calibration["foot_names"])
        self.lever = vector(calibration["camera_offset_m"], 3, "camera offset")
        self.method = method
        self.center = len(OFFSETS) // 2
        self.frames_per_run = frames_per_run
        self.max_sample_age_s = max_sample_age_ms / 1000
        offsets_ms = np.rint(OFFSETS * DT * 1000).astype(int)
        self.lead = offsets_ms >= min_lead_ms - TIME_TOLERANCE_S
        change_ms = np.abs(offsets_ms[None, :] - offsets_ms[:, None])
        self.feasible = FEASIBLE & (change_ms <= 20 - interval_guard_ms)
        legal_initial = self.feasible[self.center] & self.lead
        if not legal_initial.any() or ((method == "periodic" or frames_per_run is not None) and not self.lead[self.center]):
            raise ValueError("The requested lead time conflicts with the scheduling constraints")
        self.uses_joints = method in ("joints", "full")
        self.uses_contacts = method in ("contacts", "full")
        with np.load(weights, allow_pickle=False) as model_data:
            self.prior = model_data["prior"]
            if method in ("full", "imu_command", "joints", "contacts"):
                mode = "common" if method == "imu_command" else method
                self.objective = manifest["objectives"]["common" if mode == "common" else "full"]
                prefix = f"{mode}__{self.objective}"
                self.model = tuple(model_data[f"{prefix}__{part}"] for part in range(4))
        self.reset()

    def reset(self) -> None:
        """Start another run with an empty input history and a centered previous slot."""
        self.samples = deque()
        self.previous_choice = self.center
        self.previous_decision = None
        self.frames_scheduled = 0

    def push(self, time_s: float, imu, command, joints=None, contacts_n=None, *, available_s: float | None = None) -> None:
        if not math.isfinite(time_s) or (self.samples and time_s <= self.samples[-1][0]):
            raise ValueError("Expected strictly increasing finite telemetry timestamps")
        available_s = time_s if available_s is None else available_s
        if (not math.isfinite(available_s) or available_s < time_s
                or (self.samples and available_s < self.samples[-1][1])):
            raise ValueError("Telemetry availability must be ordered and at or after sampling")
        raw = [vector(imu, 6, "IMU", np.float32), vector(command, 3, "command", np.float32)]
        if self.uses_joints:
            raw.append(vector(joints, 2 * len(self.joint_names), "joints", np.float32))
        if self.uses_contacts:
            contacts = vector(contacts_n, len(self.foot_names), "contacts", np.float32)
            if np.any(contacts < 0):
                raise ValueError("Expected the nonnegative magnitudes of normal contact forces")
            raw.append(np.log1p(contacts))
        self.samples.append((time_s, available_s, np.concatenate(raw)))
        while self.samples[0][0] < time_s - 0.25:
            self.samples.popleft()

    def _history(self, time_s: float) -> np.ndarray:
        history = HISTORY[-1:] if self.method == "gyro_command" else HISTORY
        query = time_s + history * DT
        times = np.array([sample[0] for sample in self.samples if sample[1] <= time_s])
        indices = np.searchsorted(times, np.minimum(query + TIME_TOLERANCE_S, time_s), side="right") - 1
        if np.any(indices < 0) or np.any(query - times[indices] > self.max_sample_age_s + TIME_TOLERANCE_S):
            raise ValueError("Missing or stale telemetry at a required history timestamp")
        return np.stack([self.samples[i][2] for i in indices])

    def decide(self, time_s: float) -> dict:
        if not math.isfinite(time_s):
            raise ValueError("Expected a finite decision time")
        if self.previous_decision is not None and not math.isclose(
            time_s - self.previous_decision, PERIOD * DT, abs_tol=1e-6, rel_tol=0,
        ):
            raise ValueError("Decisions must be on consecutive 100 ms slots")
        if self.frames_per_run is not None and self.frames_scheduled >= self.frames_per_run:
            raise ValueError("The capture already scheduled its full frame budget")
        if self.method == "periodic":
            choice = self.center
        else:
            history = self._history(time_s)
            pose = nominal_motion(history[-1, 6:9], self.lever)
            if self.method == "gyro_command":
                pose[0, :, 3:] = history[-1, :3] * (HORIZON[:, None] * DT)
                cost = blur_cost(pose, self.prior)[0]
            elif self.objective == "pose_residual":
                cost = blur_cost(forecast(self.model, history[None], pose), self.prior)[0]
            else:
                mean, std, intercept, weights = self.model
                cost = (history.ravel() - mean) / std @ weights + intercept
            if not np.isfinite(cost).all():
                raise ValueError("The exposure model returned a nonfinite cost")
            allowed = self.feasible[self.previous_choice] & self.lead
            if self.frames_per_run is not None:
                remaining = self.frames_per_run - self.frames_scheduled
                if self.frames_scheduled == 0 or remaining == 1:
                    allowed &= np.arange(len(OFFSETS)) == self.center
                elif remaining == 2:
                    allowed &= self.feasible[:, self.center]
            choice = int(np.where(allowed, cost, np.inf).argmin())
        self.previous_decision = time_s
        self.previous_choice = choice
        self.frames_scheduled += 1
        delay = int(round(1000 * DT * OFFSETS[choice]))
        return {"method": self.method, "decision_s": time_s, "offset_ms": delay,
                "requested_exposure_start_s": round(time_s + delay / 1000, 9), "exposure_ms": EXPOSURE * DT * 1000}


def trigger_from_plan(plan_path: Path, run: str, frozen: Path, metadata: Path) -> Trigger:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    fingerprints = {"frozen_manifest": digest(frozen / "frozen.json"), "model": digest(frozen / "models.npz"),
                    "sensor_layout": digest(metadata), "sources": capture_hashes()}
    if plan.get("format_version") != 2 or plan["sha256"] != fingerprints:
        raise ValueError("The controlled plan does not match the frozen model, metadata or source")
    matches = [method for block in plan["matches"] for method, label in block["runs"].items() if label == run]
    if len(matches) != 1:
        raise ValueError(f"Expected one planned run called {run}")
    setup = plan["settings"]
    check_settings(setup)
    return Trigger(frozen, metadata, matches[0], setup["min_lead_ms"], frames_per_run=setup["frames_per_run"],
                   interval_guard_ms=setup["interval_guard_ms"], max_sample_age_ms=setup["max_sample_age_ms"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--method", choices=CAPTURE_METHODS)
    selection.add_argument("--capture-plan", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--min_lead_ms", type=float)
    parser.add_argument("--frames-per-run", type=int)
    parser.add_argument("--interval-guard-ms", type=float)
    parser.add_argument("--max-sample-age-ms", type=float)
    args = parser.parse_args()
    if args.capture_plan is not None:
        if args.run_id is None or any(value is not None for value in (
            args.frames_per_run, args.min_lead_ms, args.interval_guard_ms, args.max_sample_age_ms,
        )):
            parser.error("The controlled plan requires --run-id and supplies all timing options")
        trigger = trigger_from_plan(args.capture_plan, args.run_id, args.frozen, args.metadata)
    else:
        trigger = Trigger(args.frozen, args.metadata, args.method, 5.0 if args.min_lead_ms is None else args.min_lead_ms,
                          frames_per_run=args.frames_per_run,
                          interval_guard_ms=0.0 if args.interval_guard_ms is None else args.interval_guard_ms,
                          max_sample_age_ms=5.0 if args.max_sample_age_ms is None else args.max_sample_age_ms)
    for number, line in enumerate(sys.stdin, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if "decision_s" in event:
                request = trigger.decide(float(event["decision_s"]))
                if args.run_id is not None:
                    request["run"] = args.run_id
                print(json.dumps(request), flush=True)
            else:
                available = event["available_s"] if args.capture_plan is not None else event.get("available_s")
                trigger.push(float(event["time_s"]), event["imu"], event["command"], event.get("joints"), event.get("contacts_n"),
                             available_s=None if available is None and args.capture_plan is None else float(available))
        except (KeyError, TypeError, ValueError) as error:
            parser.error(f"Event {number}: {error}")
    if trigger.frames_per_run is not None and trigger.frames_scheduled != trigger.frames_per_run:
        parser.error(f"Completed {trigger.frames_scheduled} of {trigger.frames_per_run} planned slots")


if __name__ == "__main__":
    main()
