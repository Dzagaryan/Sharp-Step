"""Wait for the actual earlier camera queue, acquire its global lock and record every assignment."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl,json,os,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
D=json.loads((H/'design.json').read_text())
LANES=(0,2,4,6,8,10)
def utc():return datetime.now(timezone.utc).isoformat()+'\n'
def lane(index):
    jobs=[('physical',k) for k in D['order'][index::len(LANES)]]
    if index==0:jobs.append(('repeat',D['physical_repeat']))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    for k,p in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
        # Cache is per seat. Three older initialized lane caches are reused; extra seats start fresh.
        env[k]=f'/tmp/sharpstep-gs-phys-shard-{index+1}/{p}'
    for prefix,k in jobs:
        dest=H/prefix/k;dest.mkdir(parents=True,exist_ok=False)
        (dest/'start.txt').write_text(utc())
        with (dest/'runtime.log').open('w') as log:
            rc=subprocess.run(['taskset','-c',str(LANES[index]),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu',str(H/'native.py'),k,str(dest)],cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        (dest/('failed.txt' if rc else 'finished.txt')).write_text(utc()+str(rc)+'\n')
if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=H,check=True)
    while not (R/'north-star-half-horizon-marker-dev-v1/assignments-station-released.txt').is_file():time.sleep(1)
    with (R/'north-star-window-live-v1/station.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with ThreadPoolExecutor(len(LANES)) as pool:list(pool.map(lane,range(len(LANES))))
    (H/'station-released.txt').write_text(utc())
