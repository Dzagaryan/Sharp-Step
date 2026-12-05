"""Three assigned independent CPU lanes with a frozen within-lane acquisition order."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PYTHON='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
D=json.loads((HERE/'design.json').read_text())
LANES={'stop-01':('0,2',0),'stop-02':('4,6',1),'stop-03':('8,10',2)}

def now():return datetime.now(timezone.utc).isoformat()


def lane(route):
    cpus,shard=LANES[route]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    cache=f'/tmp/sharpstep-gs-phys-shard-{shard}'
    for name,suffix in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
        env[name]=f'{cache}/{suffix}'
    for r,arm in D['order']:
        if r!=route:continue
        case=HERE/'cases'/f'{route}-{arm}'
        case.mkdir(parents=True,exist_ok=True)
        if (case/'finished.txt').exists():continue
        if (case/'start-utc.txt').exists():raise RuntimeError(f'Unresolved previous acquisition in {case}')
        (case/'start-utc.txt').write_text(now()+'\n')
        with (case/'physical.log').open('w') as log:
            proc=subprocess.run(['taskset','-c',cpus,PYTHON,'-Bu','native.py','--clip',route,'--arm',arm],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            (case/'failed.txt').write_text(f'{proc.returncode} {now()}\n')
            raise RuntimeError(f'{case} failed, preserve log and inspect')
        for p in ['controller.json','actual-actions.npz','body-truth.npz','physics/trajectory.npz','vision/camera.json','vision/lamp-optics.json','vision/camera.npz','physics-colliders.json']:
            if not (case/p).is_file():raise FileNotFoundError(case/p)
        (case/'finished.txt').write_text(now()+'\n')


if __name__=='__main__':
    with (HERE/'acquisition.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for file in ['registration.sha256','lamp-registration.sha256']:
            subprocess.run(['sha256sum','--quiet','-c',file],cwd=HERE,check=True)
        with ThreadPoolExecutor(max_workers=3) as executor:
            results=[executor.submit(lane,r) for r in LANES]
            for res in results:res.result()
