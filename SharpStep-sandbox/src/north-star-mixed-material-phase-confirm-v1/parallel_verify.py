"""Независимая сверка на свободных ядрах: читает архив, пишет единственную отдельную квитанцию."""
import hashlib
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R=Path(__file__).resolve().parent
PY="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"
CODE="from audit import verify;import json,sys;print(json.dumps(verify('cases',*sys.argv[1:]),sort_keys=True,default=lambda x:x.item()))"


def verify():
    assert (R/"station-released-utc.txt").exists()
    assignments=json.loads((R/"design.json").read_text())["assignments"]
    groups=range(12)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    def worker(j):
        rows=[]
        for case in assignments[j::12]:
            stem="-".join(case)
            buf=subprocess.check_output(["taskset","-c",str(2*j),PY,"-Bc",CODE,*case],cwd=R,env=env)
            assert buf==(R/"cases-scores"/(stem+".json")).read_bytes(),stem
            rows.append(dict(case=stem,score_sha256=hashlib.sha256(buf).hexdigest()))
        return rows
    with ThreadPoolExecutor(12) as pool:
        records=sorted([v for rows in pool.map(worker,groups) for v in rows],key=lambda r:r["case"])
    assert len(records)==80 and all(n==1 for n in Counter(v["case"] for v in records).values())
    return records


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
