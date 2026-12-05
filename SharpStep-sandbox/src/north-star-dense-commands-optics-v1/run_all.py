"""Render the nine assigned cases on three separate CPU groups after acquisition."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
CASES=ROOT.parent/"north-star-dense-commands-dev-v1"/"cases"
CPU=("0,1,2,3","4,5,6,7","12,13,14,15")
PYTHON="/home/robotics/controlr-rsi-repro/venv/bin/python"
env=dict(os.environ, OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")


def run():
    todo={f"dense-{i:02d}-{b}" for i in range(1,4) for b in ("A","B","Z")}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        active={}
        def task(cpu,name):
            cmd=["taskset","-c",cpu,PYTHON,"optics.py",name,"--workers","3"]
            subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        while todo or active:
            for cpu,future in list(active.items()):
                if future.done():
                    future.result()
                    del active[cpu]
            ready=sorted(n for n in todo if (CASES/n/"end.txt").exists())
            for cpu,name in zip([c for c in CPU if c not in active],ready):
                if (CASES/name/"failure.txt").exists():
                    raise ValueError("Registered failed physical route: "+name)
                active[cpu]=pool.submit(task,cpu,name)
                todo.remove(name)
            if todo or active:time.sleep(.25)


if __name__=="__main__":run()
