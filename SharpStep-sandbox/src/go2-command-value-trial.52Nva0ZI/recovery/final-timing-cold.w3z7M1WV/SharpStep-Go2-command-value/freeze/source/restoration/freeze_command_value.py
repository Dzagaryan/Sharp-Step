"""Freeze the command-value trial sources and weights before new Go2 recordings."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil

from freeze_confirmation import digest, write_json
from scan_motion import CONDITIONS


CHECKPOINT = "guided_kinematic_sensor_residual"


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stand", "plan", "weights", "primary-motion", "secondary-motion", "policy", "calibration", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--sim-image-id", required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    seeds = {row["seed"] for row in plan["recordings"]}
    if len(seeds) != len(plan["recordings"]) or seeds & set(plan["development_seeds"]):
        raise ValueError("The confirmation plan needs unique seeds disjoint from development")
    for path in (args.stand / "runs").glob("exposure-*/data/metadata.json"):
        if json.loads(path.read_text())["seed"] in seeds:
            raise ValueError(f"Confirmation seed has already been recorded: {path}")
    study = args.stand / "restoration"
    policy = json.loads((args.policy / "policy.json").read_text())
    if policy["cases"] != [plan["primary_cases"][0], plan["primary_cases"][-1]]:
        raise ValueError("Frozen gating policy uses different endpoint cases")
    for name in ("control_modes.json", "imu_scale.npy", "stance_clock.json"):
        if digest(args.primary_motion / name) != digest(args.secondary_motion / name):
            raise ValueError(f"Primary and secondary motion libraries disagree on {name}")
    reference = read_source_references(args.calibration)
    cases = {case: {"sensor": asdict(CONDITIONS[case.rpartition("-wait")[0]]), "fitted_case": case}
             for case in plan["primary_cases"]}
    for row in plan["secondary_cases"]:
        cases[row["case"]] = {"sensor": asdict(CONDITIONS[row["base"]]) | row.get("sensor_overrides", {}),
                              "fitted_case": row["checkpoint"]}
    args.output.mkdir()
    for path in (*study.glob("*.py"), *study.glob("*.json"), *study.glob("*.sh")):
        copy(path, args.output / "source" / "restoration" / path.name)
    for name in ("exposure_scene.py", "record_exposure_runs.py", "run_exposure_recording.sh"):
        copy(args.stand / name, args.output / "source" / name)
    copy(args.weights / f"{CHECKPOINT}.pt", args.output / "weights" / f"{CHECKPOINT}.pt")
    for path in sorted(args.policy.glob("*")):
        if path.is_file():
            copy(path, args.output / "policy" / path.name)
    motion = args.output / "motion"
    for case in {row["fitted_case"] for row in cases.values()}:
        folder = args.primary_motion if case in plan["primary_cases"] else args.secondary_motion
        copy(folder / f"{case}.npz", motion / f"{case}.npz")
    for name in ("control_modes.json", "imu_scale.npy", "stance_clock.json"):
        copy(args.primary_motion / name, motion / name)
    write_json(motion / "replay_conditions.json", cases)
    write_json(args.output / "plan.json", plan)
    render = plan["render"] | {"seed_split": {str(seed): "confirmation" for seed in sorted(seeds)}}
    write_json(args.output / "render.json", render)
    write_json(args.output / "provenance.json", {
        "sim_image_id": args.sim_image_id, "frozen_before_new_recordings": True,
        "development_artifacts": reference,
        "robot_asset_manifest_sha256": digest(args.stand / "assets/go2-rough/SHA256SUMS"),
    })
    files = sorted(path for path in args.output.rglob("*") if path.is_file())
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.relative_to(args.output)}\n" for path in files)
    )
    print(f"Locked {len(files)} files and {len(seeds)} unseen confirmation seeds", flush=True)


def read_source_references(calibration):
    names = ("adaptive-wait.json", "frontier.json", "component-controls.json", "track-endpoints.json", "latency.json")
    return {name: digest(calibration / name) for name in names}


if __name__ == "__main__":
    main()
