"""Replay released SharpStep data and the frozen statistical decision without Isaac Sim."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def verify_manifest(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, relpath = line.split("  ", 1)
        path = folder / relpath
        with path.open("rb") as origin:
            actual = hashlib.file_digest(origin, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen input has a checksum mismatch: {relpath}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    decision = commands.add_parser("decision", help="Rebuild the statistical decision from saved raw policy measurements")
    decision.add_argument("--measurements", type=Path, required=True)
    decision.add_argument("--manifest", type=Path, required=True)
    decision.add_argument("--scoring-amendment", type=Path, help="Use a checksummed amendment tied to this freeze")
    rendering = commands.add_parser("restore", help="Re-run the output frame and tracking metrics on bundled frames")
    for name in ("dataset", "recordings", "pairs"):
        rendering.add_argument(f"--{name}", type=Path, required=True)
    rendering.add_argument("--split", default="confirmation", choices=("confirmation", "validation"))
    rendering.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    freeze = args.freeze.resolve()
    verify_manifest(freeze)
    source = freeze / "source"
    scripts = source / "restoration"
    env = os.environ | {"PYTHONPATH": os.pathsep.join(map(str, (source, scripts))),
                        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    if args.command == "decision":
        script = scripts / "score_command_frontier.py"
        if args.scoring_amendment:
            amendment = args.scoring_amendment.resolve()
            verify_manifest(amendment)
            spec = json.loads((amendment / "amendment.json").read_text())
            lock = hashlib.sha256((freeze / "SHA256SUMS").read_bytes()).hexdigest()
            if lock != spec["applies_to_freeze_manifest_sha256"]:
                raise ValueError("The scoring amendment was prepared for a different freeze")
            script = amendment / script.name
        params = ["--replay", args.measurements, "--manifest", args.manifest]
    else:
        script = scripts / "evaluate_matched_commands.py"
        plan = json.loads((freeze / "plan.json").read_text())
        params = ["--dataset", args.dataset, "--recordings", args.recordings, "--pairs", args.pairs,
                  "--motion-library", freeze / "motion", "--weights", freeze / "weights",
                  "--split", args.split, "--device", args.device, "--endpoints-only",
                  "--cases", plan["primary_cases"][0], "--track-horizon", str(plan["track_horizon"]),
                  "--track-stride", str(plan["track_stride"])]
    subprocess.run([sys.executable, "-B", str(script), *params, "--output", args.output], env=env, check=True)


if __name__ == "__main__":
    main()
