from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WRAPPER=HERE.parents[3]/"control_gs/run_single_sim.sh"


def lane(job):
    cpu,entries=job
    for kind,key in entries:
        dest=HERE/kind/key
        if (dest/"finished.txt").exists():
            continue
        dest.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with (dest/"runtime.log").open("a") as log:
            p=subprocess.run(["taskset","-c",cpu,"bash",str(WRAPPER),str(HERE/"native.py"),key,str(dest)],
                             env=env,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(f"Physics recording failed for {key}: {dest}")
        (dest/"finished.txt").write_text("0\n")
        print("committed",kind,key,flush=True)


if __name__=="__main__":
    design=json.loads((HERE/"design.json").read_text())
    jobs=[("physical",v) for v in design["order"]]+[("repeat",design["repeat"])]
    cpus=("0,1","4,5","8,9","12,13","16,17","20,21","24,25","28,29")
    subprocess.run(["sha256sum","--quiet","-c","design.sha256"],cwd=HERE,check=True)
    with ThreadPoolExecutor(len(cpus)) as pool:
        list(pool.map(lane,[(cpu,jobs[i::len(cpus)]) for i,cpu in enumerate(cpus)]))
