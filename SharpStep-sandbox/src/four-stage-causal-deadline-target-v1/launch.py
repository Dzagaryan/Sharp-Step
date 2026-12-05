"""Queue the pilot after the already running fixed-phase station allocation."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent;previous=RUNS/'four-stage-causal-deadline-pilot-v1'
stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'
env=dict(os.environ,OMP_PROC_BIND='false',OMP_WAIT_POLICY='passive',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
for k,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
    env[k]='/tmp/sharpstep-gs-phys-shard-0/'+v
previous_jobs=json.loads((previous/'design.json').read_text())['assignments'];assert len(previous_jobs)==16
while not all((previous/'cases'/f'{r}-{a}'/'finished.txt').exists() for r,a in previous_jobs):
    time.sleep(2)
with (RUNS/'north-star-window-live-v1/station.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    jobs=json.loads((HERE/'design.json').read_text())['assignments']
    for rid,dose in jobs:
        if len(sys.argv)>1 and [rid,dose]!=sys.argv[1:]:continue
        out=HERE/'cases'/f'{rid}-{dose}'
        if (out/'finished.txt').exists():continue
        out.mkdir(parents=True,exist_ok=True)
        (out/'started.txt').write_text(stamp())
        with (out/'runtime.log').open('w') as log:
            subprocess.run(['taskset','-c','8,9','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',rid,dose,'cases'],
                           cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert (out/'events.json').is_file() and (out/'vision/motor-rgb.npz').is_file()
        (out/'finished.txt').write_text(stamp());print(rid,dose,flush=True)
