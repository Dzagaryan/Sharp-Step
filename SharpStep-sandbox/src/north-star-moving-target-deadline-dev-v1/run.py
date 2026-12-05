"""Две физические копии с закреплением за отдельными ядрами."""
import concurrent.futures, datetime, json, os, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
COHORT=sys.argv[1];assert COHORT in ('calibration','cases')
D=json.loads((ROOT/('calibration-design.json' if COHORT=='calibration' else 'design.json')).read_text())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'

def lane(i):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    for key,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
        env[key]=f'/tmp/sharpstep-gs-phys-shard-{i+1}/{v}'
    for p,a in D['assignments'][i::3]:
        path=ROOT/COHORT/f'{p}-{a}';path.mkdir(parents=True,exist_ok=True)
        if (path/'end.txt').exists():continue
        if (path/'start.txt').exists():raise RuntimeError(f'unresolved {path}')
        (path/'start.txt').write_text(utc())
        with (path/'runtime.log').open('w') as log:
            r=subprocess.run(['taskset','-c',str((26,28,30)[i]),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',COHORT,p,a],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:
            (path/'failure.txt').write_text(str(r.returncode)+'\n')
            if 'Unexpected reset at simulator step' not in (path/'runtime.log').read_text():raise RuntimeError(f'infrastructure: {path}')
        else:
            assert (path/'actors.npz').is_file() and (path/'images.npz').is_file()
        (path/'end.txt').write_text(utc())

if __name__=='__main__':
    for name in (('calibration-registration.sha256' if COHORT=='calibration' else 'registration.sha256'),'collector.sha256'):subprocess.run(['sha256sum','--quiet','-c',name],cwd=ROOT,check=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for f in [pool.submit(lane,i) for i in range(3)]:f.result()
