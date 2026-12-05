"""Two isolated CPU-only Isaac simulation workers on the offboard clock."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'

def lane(i):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    base=f'/tmp/sharpstep-gs-phys-shard-{i+1}'
    for k,path in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[k]=base+'/'+path
    for route,branch in D['order'][i::2]:
        p=ROOT/'cases'/f'{route}-{branch}';p.mkdir(exist_ok=True,parents=True)
        if (p/'end.txt').exists():continue
        if (p/'start.txt').exists():raise RuntimeError(f'unresolved {p}')
        (p/'start.txt').write_text(now())
        with (p/'runtime.log').open('w') as f:
            result=subprocess.run(['taskset','-c',f'{26+2*i},{27+2*i}','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',route,branch],
                                   cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            (p/'failure.txt').write_text(str(result.returncode)+'\n')
            if 'Unexpected reset at simulator step' not in (p/'runtime.log').read_text():raise RuntimeError(f'infrastructure failure {p}')
        else:
            assert (p/'actual-actions.npz').is_file() and (p/'choices.json').is_file()
        (p/'end.txt').write_text(now())

if __name__=='__main__':
    for name in ('registration.sha256','collector.sha256'):subprocess.run(['sha256sum','--quiet','-c',name],cwd=ROOT,check=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(lane,i) for i in (0,1)]:f.result()
