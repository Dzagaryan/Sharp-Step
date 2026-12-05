from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import json,os,fcntl,subprocess

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
PREV=ROOT.parent/'north-star-visual-stop-mixture-live-v1'
PYTHON='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
PAIRS=['0,1','2,3','4,5','6,7','8,9','10,11']
def now():return datetime.now(timezone.utc).isoformat()
def lane(j):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    cache=f'/tmp/sharpstep-gs-phys-shard-{j}'
    for key,suf in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
        path=Path(cache)/suf;path.mkdir(parents=True,exist_ok=True);env[key]=str(path)
    for route,branch,arm in D['order']:
        if (int(route[-2:])-1)%len(PAIRS)!=j:continue
        case=ROOT/'cases'/f'{route}-{branch}-{arm}';case.mkdir(parents=True,exist_ok=True)
        if (case/'finished.txt').exists():continue
        if (case/'start-utc.txt').exists():raise RuntimeError(f'Unresolved attempted case {case}')
        (case/'start-utc.txt').write_text(now()+'\n')
        with (case/'physical.log').open('w') as f:
            proc=subprocess.run(['taskset','-c',PAIRS[j],PYTHON,'-Bu','native_case.py','--clip',route,'--branch',branch,'--arm',arm],
                   cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode:
            (case/'failed.txt').write_text(f'{proc.returncode} {now()}\n');raise RuntimeError(str(case))
        for name in ('identity.json','controller.json','actual-actions.npz','body-truth.npz','physics/trajectory.npz','vision/camera.json','vision/lamp-optics.json','vision/camera.npz','preview-events.json','physics-colliders.json'):
            assert (case/name).is_file()
        (case/'finished.txt').write_text(now()+'\n')
if __name__=='__main__':
    with (ROOT/'acquisition.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert len(list((PREV/'cases').glob('*/finished.txt')))==20
        subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=ROOT,check=True)
        with ThreadPoolExecutor(6) as p:
            req=[p.submit(lane,j) for j in range(6)]
            for job in req:job.result()
