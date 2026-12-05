"""Audit per-frame timing and the replayed restoration queue against the acquisition grid."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


MODES = ("guided_kinematic_sensor_residual", "guided_kinematic_joint_residual")


def read(path):
    return json.loads(path.read_text())


def replay_queue(ready, wait, compute):
    cumulative = np.cumsum(compute)
    before_frame = np.concatenate(([0.0], cumulative[:-1]))
    return cumulative + np.maximum.accumulate(ready + wait - before_frame) - ready


def verify_clip(measured, clip, protocol, budget):
    if measured["seed"] != clip["seed"]:
        raise ValueError(f"Timing seed differs from the manifest for {clip['clip']}")
    frames = clip["frames"]
    ready = 1000 * (protocol["clip_reference_start_s"] + np.arange(frames) / protocol["fps"])
    ready += (protocol["exposure_ms"] + protocol["readout_ms"]) / 2
    processing, wait, elapsed, psnr = (np.asarray(measured[key]) for key in
                                       ("processing_ms", "sensor_wait_ms", "availability_to_output_ms", "psnr_db"))
    if any(record.shape != (frames,) or not np.isfinite(record).all() for record in (processing, wait, elapsed, psnr)):
        raise ValueError(f"Incomplete or non-finite timing in {clip['clip']}")
    if np.any(processing <= 0) or np.any(wait < -1e-9) or np.any(wait > budget + 1e-9):
        raise ValueError(f"Compute or sensor wait falls outside its bounds in {clip['clip']}")
    np.testing.assert_allclose(elapsed, replay_queue(ready, wait, processing), rtol=0, atol=1e-8, err_msg=clip["clip"])
    return elapsed, processing, wait, psnr


def audit(timing, manifest, cases, split, scene):
    if timing["split"] != split or list(timing["cases"]) != cases or timing["shared_image_checkpoint"] != MODES[0]:
        raise ValueError("The timing artifact does not use the required case list, split and shared image model")
    protocol = manifest["protocol"]
    covered = {row["clip"]: row for row in manifest["clips"] if row["scene"] == scene and row["split"] == split}
    deadline = 1000 / protocol["fps"]
    if abs(timing["deadline_ms"] - deadline) > 1e-9:
        raise ValueError("The timing deadline differs from the frame cadence")
    data = {}
    for case in cases:
        budget = int(case.rsplit("-wait", 1)[1])
        modes = timing["cases"][case]
        if set(modes) != set(MODES):
            raise ValueError(f"Unexpected timing models for {case}")
        rows = {}
        for mode in MODES:
            report = modes[mode]
            measured = {row["clip"]: row for row in report["clips"]}
            if set(measured) != set(covered) or len(report["clips"]) != len(covered):
                raise ValueError(f"Missing or repeated clips for {case} {mode}")
            checked = [verify_clip(value, covered[name], protocol, budget) for name, value in measured.items()]
            elapsed, processing, wait, psnr = (np.concatenate(series) for series in zip(*checked, strict=True))
            aggregate = {"frames": len(elapsed), "p50_ms": float(np.median(elapsed)),
                         "p95_ms": float(np.quantile(elapsed, .95)), "processing_p95_ms": float(np.quantile(processing, .95)),
                         "sensor_wait_p95_ms": float(np.quantile(wait, .95)), "deadline_misses": int(np.count_nonzero(elapsed > deadline)),
                         "mean_psnr_db": float(psnr.mean())}
            np.testing.assert_allclose(list(aggregate.values()), [report[key] for key in aggregate], rtol=0, atol=1e-8,
                                       err_msg=f"Reported timing aggregate differs for {case} {mode}")
            rows[mode] = aggregate
        data[case] = rows
    return {"scope": "Verification of the saved per-frame timings and aggregates. Queueing and sensor waiting are replayed. "
                      "The host/GPU compute samples were measured on the original workstation.",
            "split": split, "scene": scene, "covered_clips_per_case_and_mode": len(covered),
            "independent_seeds": len({row["seed"] for row in covered.values()}),
            "frame_timings_checked": sum(row["frames"] for modes in data.values() for row in modes.values()), "cases": data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "manifest", "timing", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.freeze / "plan.json")
    timing = read(args.timing)
    checkpoint = args.freeze / "weights" / f"{MODES[0]}.pt"
    with checkpoint.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != timing["shared_image_checkpoint_sha256"]:
            raise ValueError("Timing used different image weights")
    result = audit(timing, read(args.manifest), plan["primary_cases"], "confirmation", "covered")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['frame_timings_checked']} per-frame timings across {len(result['cases'])} fixed budgets.")


if __name__ == "__main__":
    main()
