"""Three fixed PhysX lanes, no timed desktop/station comparisons."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent;D=json.loads((ROOT/"design.json").read_text())
PYTHON="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"
LANES=[("0,2",("mix-01","mix-04")),("4,6",("mix-02","mix-05")),("8,10",("mix-03",))]
def now():return datetime.now(timezone.utc).isoformat()
def lane(k):
    cpus,routes=LANES[k]
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1")
    cache=f"/tmp/sharpstep-gs-phys-shard-{k}"
    for name,suffix in [("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")]:env[name]=f"{cache}/{suffix}"
    for route,arm in D["order"]:
        if route not in routes:continue
        case=ROOT/"cases"/(route+"-"+arm);case.mkdir(parents=True,exist_ok=True)
        if (case/"finished.txt").exists():continue
        if (case/"start-utc.txt").exists():raise RuntimeError(f"Earlier incomplete case {case}")
        (case/"start-utc.txt").write_text(now()+"\n")
        with (case/"physical.log").open("w") as f:
            p=subprocess.run(["taskset","-c",cpus,PYTHON,"-Bu","physical.py","--clip",route,"--arm",arm],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            (case/"failed.txt").write_text(f"{p.returncode} {now()}\n")
            raise RuntimeError(f"PhysX case {case} failed")
        for name in ["controller.json","actual-actions.npz","body-truth.npz","physics/trajectory.npz","vision/camera.json","vision/lamp-optics.json","vision/camera.npz","physics-colliders.json"]:
            assert (case/name).is_file(),(case,name)
        (case/"finished.txt").write_text(now()+"\n")
        print(case.name,flush=True)
if __name__=="__main__":
    with (ROOT/"acquisition.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert json.loads((ROOT/"offline-results.json").read_text())["gate"]
        for file in ("physical-registration.sha256","offline-registration.sha256"):
            subprocess.run(["sha256sum","--quiet","-c",file],cwd=ROOT,check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for fut in [pool.submit(lane,k) for k in range(3)]:fut.result()
