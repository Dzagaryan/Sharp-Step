"""Export the independent study, frozen pipeline and lossless clips as verified ZIP files."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


README = """SharpStep Go2 independent simulation confirmation

Extract core.zip and all three frame archives into the same directory.
The packages share a root named SharpStep-Go2-confirmation-v1. SHA256SUMS
in the download folder covers each archive. freeze/SHA256SUMS covers the
preregistered software, weights and inputs inside the core archive.

Contents
  report.txt              Human-readable result and study limitations
  results/                Per-case and per-clip audit, geometry and timing JSON
  analysis/               Report generation, plotting, and export source
  launcher/               Interpreter shim and reference observability correction
  freeze/                 Frozen code, study plan, motion weights and image weights
  recordings/             Original Isaac Sim trajectory logs, including donor rollouts
  development/            Checksummed metrics that informed model and policy selection
  dataset/manifest.json   Links clips to recording folders and rollout indices
  dataset/*.npz           Lossless images and evaluation-only camera labels

The motion logs were produced in Isaac Sim PhysX. RGB frames were generated
from those poses by the included procedural renderer. All data are simulated.
The RGB benchmark is 192x108 at 30 FPS. The paired variants use blur alone,
rolling shutter alone, and both effects. The sharp target is shared.

Within each frame NPZ
  target, blur_only, rolling_only, combined: RGB uint8 [frame, row, column, RGB]
  reference_s, frame_ready_s: simulation seconds
  depth: camera-forward depth in metres at the reference pose
  row_grid: ground-truth source coordinates in pixel x/y order
  row_visible: visibility mask for row-grid evaluation

The frozen guided models receive decoded RGB and causal event streams.
Reference depth, pose and row-grid labels are used for scoring only.

Replay after extraction
  Requirements: Python 3.11+, NumPy, SciPy, OpenCV and CPU or CUDA PyTorch.
  Run from the package root:

  cp -R freeze/source replay-source
  cp launcher/observability/*.py replay-source/restoration/
  export PYTHONPATH="$PWD/replay-source"
  OPENBLAS_NUM_THREADS=1 python replay-source/restoration/evaluate_geometry.py \
    --dataset dataset --recordings recordings --motion-library freeze/motion \
    --weights freeze/weights --split confirmation --variants combined \
    --modes guided_image guided_kinematic_sensor_residual guided_imu_command_joint_targets \
    --output reproduced-geometry.json --device cpu

Use --max-frames 1 for a smoke run. Full reproduction settings are in
freeze/source/restoration/confirmation_plan.json and score_confirmation.sh.
To rebuild the report from the released metrics without repeating GPU timing:

  export PYTHONPATH="$PWD/replay-source:$PWD/replay-source/restoration"
  mkdir replay-results
  cp results/*.json replay-results/
  ln -s ../dataset replay-results/dataset
  python analysis/report_confirmation.py --run replay-results --freeze freeze \\
    --output replay-results/scientific-summary.json --report replay-results/report.txt

To repeat the pose causality audit after extracting all the frame archives:

  python analysis/audit_causal_replay.py --dataset dataset --recordings recordings --freeze freeze --output reproduced-causal-audit.json

The frozen scoring entry point expects /usr/bin/python3 for reading the plan.
The pinned Isaac image uses an internal interpreter, so mount launcher/python3
read-only at /usr/bin/python3 when calling score_confirmation.sh in that image.
The independent run used the four files in launcher/observability as read-only
overrides for their counterparts in freeze/source/restoration. The scoring
overlay uses the already-rendered and audited dataset. See
results/evaluation-observability-recovery.json for the changes and checksums.
Use the same GPU and runtime for comparable latency measurements. No simulator
is needed for replay of the bundled frames and raw telemetry.
"""


def write_archive(path, sources, extras=None):
    prefix = Path("SharpStep-Go2-confirmation-v1")
    temporary = path.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for relative, source in sources:
            archive.write(source, str(prefix / relative))
        if extras:
            for relative, content in extras.items():
                archive.writestr(str(prefix / relative), content)
    with zipfile.ZipFile(temporary) as archive:
        broken = archive.testzip()
        if broken:
            raise ValueError(f"Archive checksum failed on {broken}")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError(f"Duplicate member in {path}")
        members = len(archive.namelist())
    temporary.rename(path)
    with path.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    print(f"{path.name}: {members} verified files, {path.stat().st_size} bytes", flush=True)
    return digest


def tree(folder, destination):
    return [(Path(destination) / path.relative_to(folder), path)
            for path in sorted(folder.rglob("*")) if path.is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "scientific-summary.json").read_text())
    manifest = json.loads((args.run / "dataset/manifest.json").read_text())
    if summary["data"]["scene_clips"] != len(manifest["clips"]):
        raise ValueError("Independent dataset is incomplete")
    args.output.mkdir()
    core = tree(args.freeze, "freeze")
    core += tree(args.run / "launcher", "launcher")
    core += tree(args.run / "development", "development")
    core += [(Path("report.txt"), args.report), (Path("dataset/manifest.json"), args.run / "dataset/manifest.json")]
    core += [(Path("results") / path.name, path) for path in sorted(args.run.glob("*.json"))]
    core += [(Path("results") / path.name, path) for path in sorted(args.run.glob("*.png"))]
    analysis = Path(__file__).resolve().parent
    for name in ("report_confirmation.py", "summarize_transitions.py", "plot_confirmation_effects.py",
                 "plot_wait_curve.py", "audit_causal_replay.py", "package_confirmation.py"):
        core.append((Path("analysis") / name, analysis / name))
    recorded = set()
    sources = {row["motion_source"] for row in manifest["clips"]}
    for marker in sorted(args.recordings.glob("exposure-restoration-confirm-*/data/metadata.json")):
        folder = marker.parent.parent
        metadata = json.loads(marker.read_text())
        if metadata["seed"] in recorded:
            raise ValueError("Duplicate source seed")
        recorded.add(metadata["seed"])
        core += tree(folder / "data", Path("recordings") / folder.name / "data")
        sources.discard(folder.name)
    if sources or recorded != set(summary["data"]["seeds"]):
        raise ValueError("Source recordings differ from the independent manifest")
    groups = {"flat mesh": "flat", "wave height field": "wave", "random height field": "uneven"}
    output = {}
    core_name = "core.zip"
    output[core_name] = write_archive(args.output / core_name, core, {Path("README.txt"): README})
    for surface, label in groups.items():
        members = [(Path("dataset") / row["clip"], args.run / "dataset" / row["clip"])
                   for row in manifest["clips"] if row["surface"] == surface]
        if not members:
            raise ValueError(f"No frames for {surface}")
        name = f"frames-{label}.zip"
        output[name] = write_archive(args.output / name, members)
    (args.output / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name, sha in output.items()))


if __name__ == "__main__":
    main()
