from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent;ROOT=H.parents[2];RUNS=ROOT/'runs';OLD=RUNS/'north-star-fast-turn-preview-physics-dev-v1'
WRAPPER=ROOT/'control_gs/run_single_sim.sh'
def do(payload):
    core,items=payload
    for des,key,m,sub in items:
        dst=H/sub/key/m
        if (dst/'decision.json').is_file():continue
        dst.mkdir(parents=True,exist_ok=True)
        with (dst/'native.log').open('w') as fp:
            result=subprocess.run(['taskset','-c',str(core),'bash',str(WRAPPER),str(H/'native.py'),str(dst),str(des),key,m],stdout=fp,stderr=fp)
        if result.returncode:raise RuntimeError(str(dst))
        print(key,m,flush=True)
def launch(jobs):
    cores=[2,4,6,7]
    with ThreadPoolExecutor(4) as ex:list(ex.map(do,[(c,jobs[i::4]) for i,c in enumerate(cores)]))
if __name__=='__main__':
    des=OLD/'design.json';spec=json.loads(des.read_text())['clips']
    jobs=[(des,v['clip_id'],m,'authority') for v in spec for m in ('plus','minus')]
    jobs.insert(0,(des,spec[0]['clip_id'],'zero','authority'))
    launch(jobs)
