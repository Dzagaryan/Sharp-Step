"""Все шесть назначенных ветвей, затем один заранее назначенный нативный повтор."""
import argparse
import concurrent.futures
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
def utc():return datetime.now(timezone.utc).isoformat()+'\n'

def lane(jobs,cpu,cohort):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    for k,n in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
        env[k]=f'/tmp/sharpstep-gs-phys-shard-{1 if cpu==26 else 2 if cpu==28 else 3}/{n}'
    for rid,arm in jobs:
        path=ROOT/cohort/(rid+'-'+arm);path.mkdir(parents=True,exist_ok=True)
        if (path/'end.txt').exists():continue
        assert not (path/'start.txt').exists(),path
        (path/'start.txt').write_text(utc())
        with (path/'runtime.log').open('w') as log:
            res=subprocess.run(['taskset','-c',str(cpu),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',cohort,rid,arm],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if res.returncode:
            (path/'failure.txt').write_text(str(res.returncode)+'\n')
            raise RuntimeError(f'{path}: {res.returncode}')
        assert (path/'actors.npz').exists()
        (path/'end.txt').write_text(utc())
        print(cohort,rid,utc().strip(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cpus',type=int,nargs='+',default=[26]);ap.add_argument('--repeat',action='store_true')
    args=ap.parse_args()
    subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=ROOT,check=True)
    d=json.loads((ROOT/'design.json').read_text());jobs=d['verification_repeats' if args.repeat else 'assignments'];cohort='repeat' if args.repeat else 'cases'
    with concurrent.futures.ThreadPoolExecutor(len(args.cpus)) as pool:
        for f in [pool.submit(lane,jobs[i::len(args.cpus)],cpu,cohort) for i,cpu in enumerate(args.cpus)]:f.result()
