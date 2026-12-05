"""Render and score registered assignments on distinct cores, retaining failed logs."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CORES = (18, 19, 28, 29)
SPECS = json.loads((HERE/"design.json").read_text())["clips"]


def lane(index):
    errors = []
    for spec in SPECS[index::len(CORES)]:
        key = spec["clip_id"]
        until = time.monotonic()+1800
        while not (HERE/"motion"/f"{key}.json").exists() and time.monotonic() < until:
            time.sleep(2)
        if not (HERE/"motion"/f"{key}.json").exists():
            errors.append(key)
            continue
        for name, args in (("capture_area", [key]), ("evaluate_rgb", ["score", key])):
            cmd = ["taskset", "-c", str(CORES[index]), sys.executable, "-u", "-B", str(HERE/f"{name}.py"), *args]
            with (HERE/"logs"/f"{name}-{key}.log").open("a") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                errors.append(key)
                break
        print(key, "failed" if key in errors else "finished", flush=True)
    return errors


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    (HERE/"logs").mkdir(exist_ok=True)
    for manifest in ("registration.sha256", "optics.sha256"):
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=HERE, check=True)
    with ThreadPoolExecutor(len(CORES)) as pool:
        failed = sum(pool.map(lane, range(len(CORES))), [])
    if failed:
        raise RuntimeError(f"See per-seed logs for incomplete routes {failed}")
    subprocess.run([sys.executable, "-B", str(HERE/"evaluate_rgb.py"), "summarize"], check=True)
