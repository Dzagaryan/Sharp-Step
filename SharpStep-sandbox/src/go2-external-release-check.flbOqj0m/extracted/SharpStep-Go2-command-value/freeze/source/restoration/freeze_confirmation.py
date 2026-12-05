"""Snapshot confirmation inputs and reject reused or previously recorded test seeds."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil

from scan_motion import CONDITIONS


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stand", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--transition-development", required=True, type=Path)
    parser.add_argument("--sim-image-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    study = args.stand / "restoration"
    plan = json.loads((study / "confirmation_plan.json").read_text())
    prior = set(plan["seeds_are_independent_of_development"])
    targets = {entry["seed"] for entry in plan["recordings"]}
    if len(targets) != len(plan["recordings"]) or targets & prior:
        raise ValueError("Confirmation seeds must be unique and disjoint")
    for path in (args.stand / "runs").glob("exposure-*/data/metadata.json"):
        if json.loads(path.read_text())["seed"] in targets:
            raise ValueError(f"Reserved confirmation seed has already been recorded: {path}")
    args.output.mkdir()
    source = args.output / "source"
    restoration = source / "restoration"
    restoration.mkdir(parents=True)
    for path in (*study.glob("*.py"), *study.glob("*.json"), *study.glob("*.sh"), study / "README.md"):
        shutil.copyfile(path, restoration / path.name)
    for name in ("exposure_scene.py", "record_exposure_runs.py", "run_exposure_recording.sh"):
        shutil.copyfile(args.stand / name, source / name)
    bench = json.loads((study / "transition_smoke_protocol.json").read_text())
    bench.update({"status": "Independent confirmation locked before recording",
                  "scenes": ["open", "obstacles"], "all_rollouts": False,
                  "report_profile_attrition": True,
                  "seed_split": {str(seed): "confirmation" for seed in sorted(targets)},
                  "notes": "New seeds and independent scene layouts; first valid rollout per maneuver family."})
    write_json(args.output / "render_protocol.json", bench)
    model_root = args.output / "weights"
    model_root.mkdir()
    for mode in plan["image_modes"]:
        shutil.copyfile(args.development / "train" / f"{mode}.pt", model_root / f"{mode}.pt")
    library = args.output / "motion"
    library.mkdir()
    base = args.development / "scan_motion"
    waits = args.development / "primary_wait_models"
    cases = {}
    for name, condition in CONDITIONS.items():
        budgets = [0, 5, 10, 15, 20, 25] if name == "50Hz_20ms" else [0]
        for wait in budgets:
            case = f"{name}-wait{wait}"
            cases[case] = {"sensor": asdict(condition), "fitted_case": case}
            folder = waits if name == "50Hz_20ms" else base
            shutil.copyfile(folder / f"{case}.npz", library / f"{case}.npz")
    primary = CONDITIONS["50Hz_20ms"]
    stress = {
        "50Hz_delay50": replace(primary, delay_ms=50),
        "50Hz_offset5": replace(primary, offset_ms=5),
        "50Hz_noise25": replace(primary, noise_fraction=.25),
        "50Hz_bias10": replace(primary, bias_fraction=.10),
        "50Hz_loss": replace(primary, drop_fraction=.10, outage_ms=(3400, 3700)),
    }
    for name, condition in stress.items():
        cases[f"{name}-wait0"] = {"sensor": asdict(condition), "fitted_case": plan["primary_case"]}
    if set(cases) != set(plan["wait_cases"] + plan["secondary_cases"]):
        raise ValueError("Frozen motion library and case plan differ")
    write_json(library / "replay_conditions.json", cases)
    for name in ("control_modes.json", "imu_scale.npy"):
        if digest(base / name) != digest(waits / name):
            raise ValueError(f"Development normalization mismatch: {name}")
        shutil.copyfile(waits / name, library / name)
    references = [
        args.development / "image-geometry.json",
        args.development / "paired-primary-development.json",
        args.development / "adaptive_wait/metrics.json",
        args.development / "oracle-headroom.json",
        args.development / "feature-tracks-calibrated.json",
        args.transition_development / "guided_imu_command.json",
        args.transition_development / "guided_imu_command_joint_targets.json",
        args.stand / "assets/go2-rough/SHA256SUMS",
    ]
    write_json(args.output / "development_provenance.json", {
        "frozen_before_confirming_recordings": True,
        "inputs": {str(path): digest(path) for path in references},
        "sim_image_id": args.sim_image_id,
    })
    files = sorted(path for path in args.output.rglob("*") if path.is_file())
    (args.output / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.relative_to(args.output)}\n" for path in files))
    print(f"Locked {len(files)} input files and {len(targets)} unseen seeds: {args.output}", flush=True)


if __name__ == "__main__":
    main()
