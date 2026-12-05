"""Run frozen independent closed loops and score individual arms without opening group estimates."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
wrapper=here.parents[2]/"control_gs/run_single_sim.sh"
cores=("0,1","8,9","16,17","20,21","22,23")


def lane(index):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",MPLCONFIGDIR="/tmp/sharpstep-mpl-fig")
    jobs=[line.split() for line in (here/"order.tsv").read_text().splitlines()]
    for key,mode in jobs[index::len(cores)]:
        dest=here/"runs"/key/mode
        dest.mkdir(parents=True,exist_ok=True)
        if not (dest/"vision/pointing.json").exists():
            with (dest/"sim.log").open("a") as log:
                subprocess.run(["taskset","-c",cores[index],"bash",str(wrapper),str(here/"native.py"),
                                "--clip",key,"--mode",mode,"--output",str(dest)],cwd=here,env=env,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (dest/"metrics.json").exists():
            with (dest/"score.log").open("a") as log:
                subprocess.run(["taskset","-c",cores[index],sys.executable,"-B",str(here/"evaluate.py"),"--one",key,mode],
                               cwd=here,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print("committed",key,mode,flush=True)


if __name__=="__main__":
    subprocess.run(["sha256sum","--quiet","-c","design.sha256"],cwd=here,check=True)
    with ThreadPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,range(len(cores))))
    subprocess.run([sys.executable,"-B",str(here/"evaluate.py")],cwd=here,check=True)
