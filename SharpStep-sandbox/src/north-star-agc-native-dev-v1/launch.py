from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import importlib.util
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
base=ROOT.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("native_station",base/"run.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.ROOT=ROOT
d=json.loads((ROOT/"design.json").read_text())

if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("live","clock")
    lanes=1 if mode=="live" else 6
    with (base/"station.lock").open("r") as station:
        fcntl.flock(station,fcntl.LOCK_EX)
        for name in ("registration.sha256","collector.sha256"):
            subprocess.run(["sha256sum","--quiet","-c",name],cwd=ROOT,check=True)
        items=d["order"] if mode=="live" else d["calibration"]
        with ThreadPoolExecutor(max_workers=lanes) as pool:
            tasks=[pool.submit(runner.lane,mode,i,lanes,items) for i in range(lanes)]
            for task in tasks:
                task.result()
