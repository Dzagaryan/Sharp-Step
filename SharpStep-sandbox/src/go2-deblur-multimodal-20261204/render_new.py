"""Render registered routes after their acquisition directories have been committed."""
from concurrent.futures import ThreadPoolExecutor
from time import sleep
from pathlib import Path
import subprocess
import sys
import os
from data import HERE,STORE,read

def work(entry):
    output=STORE/entry["key"]/"ready.json"
    if output.exists():return
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,__file__,"one",entry["key"]],env=env,check=True)
if __name__=="__main__":
    rows=read(HERE/"routes.json")
    if len(sys.argv)>1:
        from data import build
        build(next(r for r in rows if r["key"]==sys.argv[2]))
    else:
        todo={r["key"]:r for r in rows if r["split"] in ("validation","test")}
        with ThreadPoolExecutor(3) as pool:
            jobs=[]
            while todo:
                for key,r in list(todo.items()):
                    if Path(r["motion"]).is_file():
                        jobs.append(pool.submit(work,r));del todo[key]
                for j in jobs:
                    if j.done():j.result()
                if todo:sleep(3)
            for j in jobs:j.result()
