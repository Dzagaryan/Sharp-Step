import argparse, concurrent.futures, datetime, fcntl,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/"design.json").read_text())
P="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"

def lane(mode,index,count,items):
    mask="8,9" if mode=="live" else f"{index*2},{index*2+1}"
    cache=f"/tmp/sharpstep-gs-phys-shard-{index}"
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
        OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1",SHARPSTEP_RENDER_CPUS="0,2,4,6,12,14",
        SHARPSTEP_FINISH_CPU="10",SHARPSTEP_PHOTON_TILE_MODE="parallel",SHARPSTEP_PHOTON_READ_CPU="22",SHARPSTEP_PHOTON_SHOT_CPUS="16,17,18,19,20,21")
    for k,v in [("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")]:
        env[k]=f"{cache}/{v}"
    for args in items[index::count]:
        args=list(map(str,args))
        folder=ROOT/("cases" if mode=="live" else "clock")/"-".join(args)
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"finished.txt").exists():continue
        if (folder/"started.txt").exists():raise RuntimeError(f"Unresolved attempt {folder}")
        stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
        (folder/"started.txt").write_text(stamp()+"\n")
        with (folder/"runtime.log").open("w") as log:
            result=subprocess.run(["taskset","-c",mask,P,"-Bu","system.py",mode,*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            (folder/"failed.txt").write_text(str(result.returncode)+"\n")
            raise RuntimeError(f"Acquisition failed: {folder}")
        required=["actual-actions.npz","body-truth.npz","bus.json","physics/trajectory.npz","physics-colliders.json"]
        required+=["wall-clock.json","vision/motor-rgb.npz","vision/camera.json"] if mode=="live" else ["clock.json"]
        assert all((folder/p).is_file() for p in required)
        (folder/"finished.txt").write_text(stamp()+"\n")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("live","clock"))
    mode=parser.parse_args().mode
    with (ROOT/"station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
        n=1 if mode=="live" else 6
        items=D["order" if mode=="live" else "calibration"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            jobs=[pool.submit(lane,mode,i,n,items) for i in range(n)]
            for job in jobs:job.result()
