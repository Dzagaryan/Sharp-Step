"""Collect the registered motion data, with recoverable per-seed native recorder logs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CLIPS = json.loads((HERE / "design.json").read_text())["clips"]
CORES = ("16,17", "26,27")

def lane(index):
    failures = []
    for spec in CLIPS[index::len(CORES)]:
        key = spec["clip_id"]
        if all((HERE/"motion"/(key+ext)).is_file() for ext in (".npz", ".json")):
            continue
        logfile = HERE/"logs"/(key+".log")
        scratch = "/tmp/sharpstep-area-noise-20261128-" + str(index)
        cmd = ["taskset", "-c", CORES[index], sys.executable, "-B",
               str(HERE.parents[2]/"control_gs/motions.py"), "corpus", "--clip", key,
               "--design", str(HERE/"design.json"), "--scratch", scratch]
        with logfile.open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            failures.append(key)
        print(key, result.returncode, flush=True)
    return failures

if __name__ == "__main__":
    subprocess.run(["sha256sum", "--quiet", "-c", "registration.sha256"], cwd=HERE, check=True)
    (HERE/"logs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(len(CORES)) as pool:
        failures = sum(pool.map(lane, range(len(CORES))), [])
    if failures:
        raise RuntimeError(f"Missing native recordings for {failures}")
