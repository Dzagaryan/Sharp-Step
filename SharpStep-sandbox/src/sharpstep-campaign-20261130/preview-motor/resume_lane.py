from pathlib import Path
import os
import subprocess
import sys
from run_cohort import H,D,ROOT,W,lane
import json
import numpy as np
s=json.loads((D/'design.json').read_text())
allrows=[('runs',c['clip_id'],m) for c in s['clips'] for m in ['zero','minus','plus']]
rng=np.random.default_rng(631204);rows=[allrows[i] for i in rng.permutation(len(allrows))];rows.extend([('repeat',s['families'][0]+'-reverse',m) for m in ['plan','late']])
dest=None
for i,c in enumerate([2,4,6,7]):
    if c==int(sys.argv[1]):dest=rows[i::4];break
assert dest is not None
for kind,k,m in dest:
    p=D/kind/k/m
    if (p/'decision.json').exists():continue
    p.mkdir(parents=True,exist_ok=True)
    with (p/'retained.log').open('w') as log:
        a=subprocess.run(['taskset','-c',str(c),'bash',str(W),str(H/'recover_native.py'),str(p),str(D/'design.json'),k,m],stdout=log,stderr=log)
    if a.returncode:raise RuntimeError(str(p))
    with (D/'launch.log').open('a') as f:
        f.write(f'committed {kind} {k} {m} using reset-aware writer\n')
