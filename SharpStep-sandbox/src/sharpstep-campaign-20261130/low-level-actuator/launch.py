from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WRAPPER=HERE.parents[2]/'control_gs/run_single_sim.sh'
phase=sys.argv[1]
spec=json.loads((HERE/phase/'design.json').read_text())
jobs=[('captures',k) for k in spec['order']]+[('repeat',phase+'-001-policy')]
if phase=='confirm': assert (HERE/'frozen.json').exists()
def lane(cj):
    cpu,rows=cj
    for where,k in rows:
        dest=HERE/phase/where/k
        if (dest/'done').exists():continue
        dest.mkdir(exist_ok=True,parents=True)
        with (dest/'run.log').open('w') as log:
            comp=subprocess.run(['taskset','-c',str(cpu),'bash',str(WRAPPER),str(HERE/'native.py'),phase,k,str(dest)],stdout=log,stderr=subprocess.STDOUT)
        if comp.returncode:raise RuntimeError(str(dest))
        (dest/'done').write_text('0\n')
        print(k,where,flush=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(lane,[(cpu,jobs[i::4]) for i,cpu in enumerate([18,19,20,21])]))
