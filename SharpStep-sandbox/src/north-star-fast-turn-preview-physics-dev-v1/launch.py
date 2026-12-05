"""Один запуск на назначение, отдельные каталоги кэша и собственное повторение."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl,json,os,subprocess,time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT.parent
D = json.loads((ROOT/"design.json").read_text())
def stamp():
    return datetime.now(timezone.utc).isoformat()+"\n"

def lane(i):
    jobs = [(c["clip_id"],"physical") for c in D["clips"][i::3]]
    if i==0:
        jobs.append(("turn-01-keep","repeat"))
    env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1")
    for k,p in (("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")):
        env[k]=f"/tmp/sharpstep-gs-phys-shard-{i+1}/{p}"
    for key,folder in jobs:
        out=ROOT/folder/key
        out.mkdir(exist_ok=False,parents=True)
        (out/"start.txt").write_text(stamp())
        with (out/"runtime.log").open("w") as log:
            process=subprocess.run(["taskset","-c",str([26,28,30][i]),"/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python","-Bu",str(ROOT/"native.py"),key,str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
        (out/("failed.txt" if process.returncode else "finished.txt")).write_text(stamp()+str(process.returncode)+"\n")

if __name__=="__main__":
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
    while not (R/"north-star-actor-clock-phase-dev-v1/assignments-station-released.txt").is_file():
        time.sleep(1)
    with (R/"north-star-window-live-v1/station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(lane,range(3)))
    (ROOT/"station-released.txt").write_text(stamp())
