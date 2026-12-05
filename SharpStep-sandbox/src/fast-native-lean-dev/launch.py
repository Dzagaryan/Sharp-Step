import concurrent.futures
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from capability import pace, samples
from equivalence import pair

ROOT=Path(__file__).resolve().parent;prior=ROOT.parent/"north-star-window-live-v1"
d=json.loads((ROOT/"experiment.json").read_text())
physics="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"
def save(name,obj):
    path=ROOT/name;temp=path.with_suffix(".tmp");temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");temp.replace(path)
def run(rate,mode,row,lane=0):
    folder=ROOT/str(rate)/("cases" if mode=="live" else "clock")/"-".join(map(str,row))
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"finished.txt").is_file():return folder
    if (folder/"started.txt").exists():raise RuntimeError(f"Unresolved physical attempt {folder}")
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    (folder/"started.txt").write_text(stamp()+"\n")
    roles="8,9" if mode=="live" else f"{lane*2},{lane*2+1}"
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1",
             SHARPSTEP_RENDER_CPUS="0,2,4,6,12,14",SHARPSTEP_FINISH_CPU="10",SHARPSTEP_PHOTON_TILE_MODE="parallel",SHARPSTEP_PHOTON_READ_CPU="22",SHARPSTEP_PHOTON_SHOT_CPUS="16,17,18,19,20,21")
    for k,v in (("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")):env[k]=f"/tmp/sharpstep-gs-phys-shard-{lane}/{v}"
    args=["taskset","-c",roles,physics,"-Bu","native.py",str(rate),mode,*map(str,row)]
    with (folder/"runtime.log").open("w") as log:
        res=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    if res.returncode:
        (folder/"failed.txt").write_text(str(res.returncode))
        raise RuntimeError(f"Native execution failed {folder}")
    assert all((folder/k).is_file() for k in ("native-clock.npz","actual-actions.npz","physics/trajectory.npz","vision/motor-rgb.npz" if mode=="live" else "clock.json"))
    (folder/"finished.txt").write_text(stamp()+"\n")
    return folder

def main():
    with (prior/"station.lock").open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for manifest in ("registration.sha256","integration.sha256"):
            subprocess.run(["sha256sum","--quiet","-c",manifest],cwd=ROOT,check=True)
        forced={}
        jobs=[(hz,[d["routes"][0],"left",dose]) for hz in d["rates"] for dose in d["qualification_calibration"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(run,hz,"clock",row,i) for i,(hz,row) in enumerate(jobs)]
            for (hz,row),res in zip(jobs,futures,strict=True):
                folder=res.result()
                forced[f"{hz}/{row[-1]}"]=dict(native=samples(folder,hz),equivalence=pair(folder,hz))
        save("forced-equivalence.json",forced)
        gate={};matched={}
        for hz in d["rates"]:
            data=[]
            for row in d["qualifications"][str(hz)]:
                folder=run(hz,"live",row)
                matched[f"{hz}/{row[2]}"]=pair(folder,hz,True)
                data.append(pace(folder,hz,d["gate"]))
                print(hz,row[2],data[-1]["checks"],flush=True)
                save("optical-equivalence.json",matched)
            gate[str(hz)]=data
            save("qualification.json",gate)
        selected=next((hz for hz in d["rates"] if all(p["eligible"] for p in gate[str(hz)])),None)
        save("frequency.json",dict(rate=selected,all_gates_pass=selected is not None))
        designs={hz:json.loads((ROOT/str(hz)/"design.json").read_text()) for hz in d["rates"]}
        if selected is not None:
            for row in designs[selected]["order"]:run(selected,"live",row)
        doses=[(hz,row) for hz,design in designs.items() for row in design["calibration"] if hz==selected or row[0]==d["routes"][0]]
        def lane(i):
            for hz,row in doses[i::4]:run(hz,"clock",row,i)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(lane,range(4)):pass
        save("collection.json",dict(rate=selected,live=6+(13 if selected is not None else 0),calibrations=len(doses)))

if __name__=="__main__":main()
