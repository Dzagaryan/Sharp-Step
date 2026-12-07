"""Resume terminal scoring from a named stage using unchanged frozen commands."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from replay_command_value import verify_manifest


STAGES = ("render", "dataset-audit", "donors", "clocks", "timing", "wait-policies",
          "frontier", "command-controls", "sensor-stress", "oracle")
MARKERS = ('"$src/paired_benchmark.py"', '"$src/audit_paired_benchmark.py"', '"$src/transition_pairs.py"',
           'for path in /recordings/', 'nvidia-smi --query-gpu=', '"$src/evaluate_matched_wait.py"',
           '"$src/score_command_frontier.py"', '--output /results/joint-controls.json',
           '--output /results/secondary.json', '"$src/evaluate_restore_oracle.py"')
DOCKER = ["env", "-u", "DOCKER_HOST", "-u", "DOCKER_CONTEXT", "docker", "--host", "unix:///var/run/docker.sock"]


def score_commands(source, stage, skip_frontier=False):
    """Keep the original setup and complete command blocks from the requested stage."""
    lines = source.read_text().splitlines(keepends=True)
    offsets = []
    for index, marker in enumerate(MARKERS):
        matches = [i for i, line in enumerate(lines) if marker in line]
        if len(matches) != 1:
            raise ValueError(f"Unexpected frozen scorer layout at {STAGES[index]}")
        line = matches[0]
        while line > 0 and lines[line - 1].rstrip().endswith("\\"):
            line -= 1
        offsets.append(line)
    if offsets != sorted(set(offsets)):
        raise ValueError("Frozen scoring stage boundaries overlap or are out of order")
    index = STAGES.index(stage)
    blocks = []
    for position in range(index, len(STAGES)):
        if skip_frontier and STAGES[position] == "frontier":
            continue
        end = offsets[position + 1] if position + 1 < len(STAGES) else len(lines)
        blocks.extend(lines[offsets[position]:end])
    return "".join(lines[:offsets[0]] + blocks)


def load(path):
    return json.loads(path.read_text())


def check_inputs(freeze, recordings, output, stage, skip_frontier):
    plan = load(freeze / "plan.json")
    enrolled = []
    for path in recordings.glob("exposure-command-value-confirm-*/data/metadata.json"):
        if not path.with_name("trajectories.npz").is_file():
            raise ValueError(f"Missing trajectory file beside {path}")
        enrolled.append(load(path)["seed"])
    expected = {row["seed"] for row in plan["recordings"]}
    if set(enrolled) != expected or len(enrolled) != len(expected):
        raise ValueError("The complete frozen cohort must be available before resuming scoring")
    if stage == "render":
        if (output / "dataset").exists():
            raise ValueError("Use a new output directory when re-rendering. The previous data remain available for diagnosis.")
        return
    manifest = load(output / "dataset/manifest.json")
    lock = hashlib.sha256((freeze / "render.json").read_bytes()).hexdigest()
    if manifest["source_protocol_sha256"] != lock or manifest["smoke"]:
        raise ValueError("Existing dataset does not match the complete frozen render protocol")
    if {row["seed"] for row in manifest["clips"]} != expected:
        raise ValueError("Existing render did not cover the enrolled seeds")
    if any(not (output / "dataset" / row["clip"]).is_file() for row in manifest["clips"]):
        raise ValueError("The current dataset is missing files listed in its manifest")
    for boundary, name in (("donors", "dataset-audit.json"), ("clocks", "event-pairs.json"),
                           ("wait-policies", "latency-covered.json"), ("frontier", "adaptive-wait.json"),
                           ("sensor-stress", "joint-controls.json"), ("oracle", "secondary.json")):
        if STAGES.index(stage) >= STAGES.index(boundary):
            value = load(output / name)
            if not value:
                raise ValueError(f"Resume requires a completed {name}")
    if STAGES.index(stage) >= STAGES.index("frontier"):
        wait = load(output / "adaptive-wait.json")
        for mode in ("kinematic_sensor_residual", "kinematic_joint_residual"):
            if {row["seed"] for row in wait["modes"][mode]["clips"]} != expected:
                raise ValueError(f"Partial adaptive wait coverage for {mode}")
        if skip_frontier:
            count = dict.fromkeys(expected, 0)
            for row in wait["modes"]["kinematic_sensor_residual"]["clips"]:
                count[row["seed"]] += sum(w["sharp_trackable"] for event, windows in row["tracks"].items()
                                         if event != "steady" for w in windows)
            missing = [seed for seed, total in count.items() if not total]
            if not missing:
                raise ValueError("Every seed has tracking coverage. Run the frozen frontier analysis.")
            print(f"Continue secondary scoring with the primary result withheld for missing track coverage in {sorted(missing)}")
        elif STAGES.index(stage) >= STAGES.index("command-controls"):
            if set(load(output / "frontier.json")["seeds"]) != expected:
                raise ValueError("Existing primary analysis did not include every seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "recordings", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--from-stage", choices=STAGES, required=True)
    parser.add_argument("--withhold-frontier", action="store_true", help="Continue after verified missing primary track coverage")
    parser.add_argument("--print-command", action="store_true", help="Print the unchanged scoring commands for inspection")
    args = parser.parse_args()
    if args.withhold_frontier and STAGES.index(args.from_stage) < STAGES.index("frontier"):
        parser.error("First complete the wait-policy data required to verify tracking coverage")
    freeze, recordings, output = (item.resolve() for item in (args.freeze, args.recordings, args.output))
    verify_manifest(freeze)
    source = freeze / "source/restoration/score_command_value_confirmation.sh"
    text = score_commands(source, args.from_stage, args.withhold_frontier)
    if args.print_command:
        print(text, end="")
        return
    live = subprocess.check_output([*DOCKER, "ps", "--format", "{{.Names}}"], text=True).splitlines()
    for name in live:
        if not name.startswith("sharpstep-command-confirm-"):
            continue
        mounts = json.loads(subprocess.check_output([*DOCKER, "inspect", "--format", "{{json .Mounts}}", name], text=True))
        if any(Path(mount["Source"]).resolve() == output for mount in mounts):
            raise ValueError(f"Scoring is still live in {name}")
    check_inputs(freeze, recordings, output, args.from_stage, args.withhold_frontier)
    output.mkdir(exist_ok=True)
    image = load(freeze / "provenance.json")["sim_image_id"]
    command = [*DOCKER, "run", "--rm", "--init", "--pull=never", "--network=none", "--gpus", "device=0", "--shm-size=1g",
               "--name", f"sharpstep-command-confirm-resume-{os.getpid()}", "--user", f"{os.getuid()}:{os.getgid()}",
               "-e", "PYTHONPATH=/freeze/source", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=2",
               "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility", "--mount", f"type=bind,source={freeze},target=/freeze,readonly",
               "--mount", f"type=bind,source={recordings},target=/recordings,readonly",
               "--mount", f"type=bind,source={output},target=/results", "--entrypoint", "/bin/bash", "-i", image, "-s"]
    subprocess.run(command, input=text, text=True, check=True)


if __name__ == "__main__":
    main()
