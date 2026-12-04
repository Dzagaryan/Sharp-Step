"""Run independent headless Go2 trials for the frozen action deadline experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

STAND = Path(__file__).resolve().parents[1]
ISAAC = Path("/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python")

def run(job):
    route, probe, age, mode, root, python = job
    label = "baseline" if probe is None else f"frame-{probe:02d}-age-{age:03d}"
    arm = root / route / (label if mode == "raw" else mode + "-" + label)
    if (arm / "vision/controller.json").exists() and (arm / "physics/metadata.json").exists():
        return
    arm.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sharpstep-action-clock-") as work:
        env = os.environ | {"OMNI_KIT_ACCEPT_EULA":"YES", "OPENBLAS_NUM_THREADS":"1",
                            "OMP_NUM_THREADS":"2", "PYTHONDONTWRITEBYTECODE":"1"}
        for key, directory in [("WARP_CACHE_PATH","warp"),("XDG_CACHE_HOME","cache"),
                               ("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),
                               ("XDG_STATE_HOME","state")]:
            env[key] = str(Path(work) / directory)
        command = [str(python), "-B", "-u", str(STAND / "control_gs/run_visual_servo.py"),
                   "--design", str(root / "design.json"), "--output", str(arm), "--clip",
                   route, "--mode", mode, "--trace-only"]
        if probe is not None:
            command.extend(["--probe-frame", str(probe), "--probe-min-age-ms", str(age)])
        with arm.with_suffix(".log").open("w") as out:
            subprocess.run(command, cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    print(f"Recorded {route} {arm.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=["calibration","challenge","policy"], default="calibration")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--python", type=Path, default=ISAAC)
    args = parser.parse_args()
    root = args.root.resolve()
    design = json.loads((root / "design.json").read_text())
    jobs = []
    for route in design["clips"]:
        if route["split"] != ("calibration" if args.stage == "calibration" else "challenge"):
            continue
        clip = route["clip_id"]
        jobs.append((clip, None, 0, "raw", root, args.python))
        for phase, meta in design["classes"].items():
            if args.stage == "calibration":
                jobs.extend((clip,meta["probe"],dose,"raw",root,args.python) for dose in design["ages_ms"])
            if args.stage == "challenge":
                limits = json.loads((root / "calibrated-limits.json").read_text())
                for probe in (meta["probe"], design["validation_extra_probe"][phase]):
                    age = limits["classes"][phase]["safe_age_ms"]
                    if age is None:
                        continue
                    center = (probe + .5)/30
                    tick = math.floor((center + age/1000) * design["control_hz"] + 1.e-8)
                    achieved_age = (tick/design["control_hz"]-center)*1000
                    # A request just below the tick tests the largest actuator age within the limit.
                    jobs.append((clip,probe,int(math.floor(achieved_age+1.e-8)),"raw",root,args.python))
        if args.stage == "policy":
            for mode in ("sensor","sensor_wait25","commands","fusion"):
                jobs.append((clip,None,0,mode,root,args.python))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))
