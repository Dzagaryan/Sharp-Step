"""Take the native station after the already registered PRE confirmation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
def run_lane(lane):
    design=json.loads((HERE/"design.json").read_text())
    names=[s["clip_id"] for s in design["clips"]]
    assignments=[("physical",k) for k in names[lane::3]]
    if lane==0:
        assignments.append(("repeat",names[0]))
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1")
    for k,sub in (("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")):
        env[k]=f"/tmp/sharpstep-gs-phys-shard-{lane+1}/{sub}"
    for folder,key in assignments:
        out=HERE/folder/key
        if (out/"finished.txt").is_file():
            continue
        out.mkdir(parents=True,exist_ok=True)
        with (out/"native.log").open("w") as log:
            ret=subprocess.run(["taskset","-c",str([8,14,20][lane]),"/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python","-Bu",str(HERE/"native.py"),key,str(out)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
        (out/("failed.txt" if ret.returncode else "finished.txt")).write_text(str(ret.returncode)+"\n")
        if ret.returncode:
            break

if __name__=="__main__":
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=HERE,check=True)
    while not (RUNS/"north-star-preview-shape-confirm-v1/station-released.txt").exists():
        time.sleep(3)
    with (RUNS/"north-star-window-live-v1/station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(run_lane,range(3)))
    (HERE/"station-released.txt").write_text(datetime.now(timezone.utc).isoformat()+"\n")
