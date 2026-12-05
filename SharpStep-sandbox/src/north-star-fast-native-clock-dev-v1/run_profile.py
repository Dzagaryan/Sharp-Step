from datetime import datetime,timezone
import json
import os
import subprocess
import fcntl
from pathlib import Path

ROOT=Path(__file__).resolve().parent
store=ROOT/"profile";row=["acquisition-confirm-01","left","Sx","stop"]
folder=store/"1000/cases"/"-".join(row)
folder.mkdir(parents=True,exist_ok=True)
with (ROOT.parent/"north-star-window-live-v1/station.lock").open("r") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (folder/"started.txt").is_file(): raise ValueError("Unresolved or already completed profiling execution")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
             OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1",SHARPSTEP_RENDER_CPUS="0,2,4,6,12,14",SHARPSTEP_FINISH_CPU="10",
             SHARPSTEP_PHOTON_TILE_MODE="parallel",SHARPSTEP_PHOTON_READ_CPU="22",SHARPSTEP_PHOTON_SHOT_CPUS="16,17,18,19,20,21")
    for k,v in (("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")):
        env[k]=f"/tmp/sharpstep-gs-phys-shard-0/{v}"
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    (folder/"started.txt").write_text(stamp()+"\n")
    with (folder/"runtime.log").open("w") as log:
        subprocess.run(["taskset","-c","8,9","/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python","-Bu","profile_native.py",
                        "1000","live",*row],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert (folder/"cpu-profile.json").exists()
    (folder/"finished.txt").write_text(stamp()+"\n")
from score_native import score_one
import score_native
score_native.BASE=store
(store/"scores").mkdir(exist_ok=True)
score_one((1000,row,store,23))
