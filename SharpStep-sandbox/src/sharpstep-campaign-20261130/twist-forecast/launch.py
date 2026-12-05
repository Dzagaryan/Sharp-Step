from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import json

HERE=Path(__file__).resolve().parent
WRAPPER=HERE.parents[2]/"control_gs/run_single_sim.sh"
CORES=("16,17","20,21","24,25")

def lane(job):
    core,jobs=job
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for stage,key in jobs:
        target=HERE/stage/key
        if (target/"complete.json").exists():
            continue
        target.mkdir(parents=True,exist_ok=True)
        with (target/"launch.log").open("a") as f:
            result=subprocess.run(["taskset","-c",core,"bash",str(WRAPPER),str(HERE/"native.py"),key,str(target)],
                env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError((key,result.returncode,target))
        (target/"complete.json").write_text(json.dumps({"key":key,"status":"complete"})+"\n")
        print("collected",stage,key,flush=True)

if __name__=="__main__":
    d=json.loads((HERE/"design.json").read_text())
    if len(sys.argv)>1:
        jobs=[("smoke",d["clips"][0]["clip_id"])]
    else:
        jobs=[("physical",k) for k in d["order"]]+[("repeat",k) for k in d["repeats"]]
    with ThreadPoolExecutor(len(CORES)) as pool:
        list(pool.map(lane,[(c,jobs[i::len(CORES)]) for i,c in enumerate(CORES)]))
