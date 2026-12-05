"""Collect all frozen trials, preserving output of each attempt and the repeat."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
D=json.loads((H/"design.json").read_text())
def utc():
    return datetime.now(timezone.utc).isoformat()+"\n"

def lane(lane_id):
    entries=[("physical",name) for name in D["order"][lane_id::4]]
    if lane_id==3:entries.append(("repeat",D["repeat"]))
    cache=Path(f"/tmp/sharpstep-fast-rq1-native-20261128-{lane_id}")
    env=dict(os.environ,OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    for key,name in [("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),
                     ("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")]:
        env[key]=str(cache/name)
    for kind,key in entries:
        folder=H/kind/key
        if (folder/"finished.txt").exists():continue
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"start.txt").write_text(utc())
        log=folder/"runtime.log"
        if log.exists():
            log=folder/f"runtime-attempt-{len(list(folder.glob('runtime*.log')))+1}.log"
        with log.open("w") as out:
            proc=subprocess.run(["taskset","-c",f"{lane_id*2},{lane_id*2+1}",sys.executable,"-Bu",
                                 str(H/"native.py"),key,str(folder)],cwd=H,env=env,stdout=out,stderr=subprocess.STDOUT)
        (folder/("failed.txt" if proc.returncode else "finished.txt")).write_text(utc()+str(proc.returncode)+"\n")
        print(kind,key,proc.returncode,flush=True)
        if proc.returncode:raise RuntimeError(f"native acquisition failed for {key}: {log}")

if __name__=="__main__":
    subprocess.run(["sha256sum","--quiet","-c","freeze.sha256"],cwd=H,check=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
    (H/"acquisition-complete.txt").write_text(utc())
