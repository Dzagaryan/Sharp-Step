import fcntl
import importlib.util
from pathlib import Path
import json
import subprocess
root=Path(__file__).resolve().parent
base=root.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("phase_station",base/"run.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.ROOT=root
if __name__=="__main__":
    with (base/"station.lock").open("a") as station:
        fcntl.flock(station,fcntl.LOCK_EX)
        subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=root,check=True)
        runner.lane("live",0,1,json.loads((root/"design.json").read_text())["order"])
