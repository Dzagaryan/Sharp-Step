"""Архивная сверка с собственными RGB и осями считывания; не обращается к симулятору."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R=Path(__file__).resolve().parent
PY="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"


def main(stage,repeat):
    d=json.loads((R/"design.json").read_text())
    rows=d[stage]
    count=min(3,len(rows));cores=[26,28,30][:count]
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    def work(arg):
        group,core=arg
        output=[]
        for row in group:
            stem="-".join(row); path=R/"cases"/stem;started=time.monotonic()
            while not (path/"finished.txt").is_file():
                if (path/"failed.txt").is_file() or time.monotonic()-started>1000:
                    raise RuntimeError(path)
                time.sleep(1)
            if repeat:
                code="from audit import verify;import json,sys;print(json.dumps(verify('cases',*sys.argv[1:]),sort_keys=True,default=lambda x:x.item()))"
                data=subprocess.check_output(["taskset","-c",str(core),PY,"-Bc",code,*row],cwd=R,env=env)
                assert data==(R/"cases-scores"/(stem+".json")).read_bytes(),stem
                output.append(dict(case=stem,score_sha256=hashlib.sha256(data).hexdigest()))
            else:
                with (R/("audit-"+stem+".log")).open("w") as log:
                    subprocess.run(["taskset","-c",str(core),PY,"-Bu","audit.py","cases",*row],
                                   cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return output
    with ThreadPoolExecutor(count) as pool:
        groups=list(pool.map(work,[(rows[i::count],core) for i,core in enumerate(cores)]))
    if repeat:
        data=sorted([x for g in groups for x in g],key=lambda x:x["case"])
        (R/"repeated-scores.json").write_text(json.dumps(data,indent=2)+"\n")
    print(stage,len(rows),"повторено" if repeat else "проверено",datetime.datetime.now(datetime.timezone.utc).isoformat())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["pilot","main_order","assignments"])
    ap.add_argument("--repeat",action="store_true")
    a=ap.parse_args()
    main(a.stage,a.repeat)
