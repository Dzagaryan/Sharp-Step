import concurrent.futures, datetime,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
def lane(i):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    cache=f'/tmp/sharpstep-gs-phys-shard-{i+1}'
    for key,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[key]=f'{cache}/{v}'
    for p,a in D['assignments'][i::2]:
        path=ROOT/'cases'/f'{p}-{a}';path.mkdir(parents=True,exist_ok=True)
        if (path/'end.txt').exists():continue
        if (path/'start.txt').exists():raise RuntimeError(f'unresolved {path}')
        stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
        (path/'start.txt').write_text(stamp()+'\n')
        with (path/'runtime.log').open('w') as log:
            subprocess.run(['taskset','-c',f'{26+2*i},{27+2*i}','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','system.py',str(p),a],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert (path/'actors.npz').exists() and (path/'images.npz').exists()
        (path/'end.txt').write_text(stamp()+'\n')
if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=ROOT,check=True)
    subprocess.run(['sha256sum','--quiet','-c','collector.sha256'],cwd=ROOT,check=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(lane,i) for i in range(2)]:f.result()
