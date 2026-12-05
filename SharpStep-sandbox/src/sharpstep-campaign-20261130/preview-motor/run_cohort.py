from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
H=Path(__file__).resolve().parent;D=H/'confirmation';ROOT=H.parents[2];W=ROOT/'control_gs/run_single_sim.sh'
def lane(job):
    cpu,rows=job
    for kind,key,m in rows:
        folder=D/kind/key/m
        if (folder/'decision.json').exists():continue
        folder.mkdir(parents=True,exist_ok=True)
        for attempt in range(2):
            with (folder/('native.log' if attempt==0 else 'retry.log')).open('w') as log:
                pr=subprocess.run(['taskset','-c',str(cpu),'bash',str(W),str(H/'native_roi.py'),str(folder),str(D/'design.json'),key,m],stdout=log,stderr=log)
            if pr.returncode==0:break
        if pr.returncode:raise RuntimeError(str(folder))
        print('committed',kind,key,m,flush=True)
if __name__=='__main__':
    subprocess.run(['sha256sum','-c','--quiet','confirmation/implementation.sha256'],cwd=H,check=True)
    s=json.loads((D/'design.json').read_text())
    allrows=[('runs',c['clip_id'],m) for c in s['clips'] for m in ['zero','minus','plus']]
    rng=np.random.default_rng(631204);order=rng.permutation(len(allrows));rows=[allrows[i] for i in order]
    rows.extend([('repeat',s['families'][0]+'-reverse',m) for m in ['plan','late']])
    cores=[int(c) for c in os.environ.get('SHARPSTEP_PREVIEW_CORES','2,4,6,7').split(',')]
    with ThreadPoolExecutor(len(cores)) as pool:list(pool.map(lane,[(v,rows[i::len(cores)]) for i,v in enumerate(cores)]))
