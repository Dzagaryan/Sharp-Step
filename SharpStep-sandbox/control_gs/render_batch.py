"""Render a registered corpus as complete physical-motion products become available."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--priority", nargs="*", default=[])
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    base = args.root.resolve()
    specs = json.loads((base / "design.json").read_text())["clips"]
    by_id = {spec["clip_id"]:spec for spec in specs}
    if len(specs) != 60 or len(by_id) != len(specs):
        raise ValueError("Expected 60 distinct assigned five-second runs")
    backlog = sorted(by_id, key=lambda k: (k not in args.priority, k))
    render = Path(__file__).resolve().with_name("render.py")
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    log_dir = base / "render-logs"
    log_dir.mkdir(exist_ok=True)
    def run(key):
        with (log_dir/f"{key}.log").open("w") as log:
            process = subprocess.run([sys.executable,str(render),"--root",str(base),"--corpus","--clip",key],
                                     env=environment, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode != 0:
            raise RuntimeError(f"Clip {key} failed; see {log_dir / (key+'.log')}")
        return key

    futures = set()
    completed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        while backlog or futures:
            for key in list(backlog):
                if len(futures)>=args.jobs:
                    break
                if (base/"motion"/f"{key}.json").is_file() and (base/"motion"/f"{key}.npz").is_file():
                    backlog.remove(key)
                    futures.add(pool.submit(run,key))
            if not futures:
                time.sleep(3)
                continue
            done,futures = wait(futures, timeout=3, return_when=FIRST_COMPLETED)
            for job in done:
                print(f"Completed {job.result()} ({completed+1}/{len(specs)})", flush=True)
                completed += 1
    subprocess.run([sys.executable,str(render),"--root",str(base),"--corpus","--assemble"],
                   env=environment, check=True)


if __name__=="__main__": main()
