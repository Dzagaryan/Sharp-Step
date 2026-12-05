from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import importlib.util
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("station_launcher",BASE/"run.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.ROOT=ROOT
D=json.loads((ROOT/"design.json").read_text())
if __name__=="__main__":
    with (BASE/"station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
        for mode in sys.argv[1:]:
            assert mode in ("live","clock")
            n=1 if mode=="live" else 6
            with ThreadPoolExecutor(max_workers=n) as pool:
                tasks=[pool.submit(runner.lane,mode,i,n,D["order" if mode=="live" else "calibration"]) for i in range(n)]
                for task in tasks:task.result()
