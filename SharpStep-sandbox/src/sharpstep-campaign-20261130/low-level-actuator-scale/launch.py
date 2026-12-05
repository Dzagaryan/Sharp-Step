from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
HERE=Path(__file__).resolve().parent
WRAPPER=HERE.parents[2]/'control_gs/run_single_sim.sh'
jobs=[]
for phase in ('train','validation','test'):
    sp=json.loads((HERE/phase/'design.json').read_text())
    jobs.extend((phase,'captures',k) for k in sp['order'])
    jobs.append((phase,'repeat',phase+'-001-policy'))
def lane(arg):
    cpu,rows=arg
    for phase,where,key in rows:
        dest=HERE/phase/where/key
        if (dest/'done').exists():continue
        dest.mkdir(exist_ok=True,parents=True)
        with (dest/'run.log').open('w') as log:
            comp=subprocess.run(['taskset','-c',str(cpu),'bash',str(WRAPPER),str(HERE/'native.py'),phase,key,str(dest)],stdout=log,stderr=subprocess.STDOUT)
        if comp.returncode:raise RuntimeError(str(dest))
        (dest/'done').write_text('0\n');print(phase,key,flush=True)
cpus=[18,19,20,21,9,11]
with ThreadPoolExecutor(len(cpus)) as pool:
    list(pool.map(lane,[(cpu,jobs[i::len(cpus)]) for i,cpu in enumerate(cpus)]))
