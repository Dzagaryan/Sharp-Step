import os,subprocess,json,concurrent.futures
from datetime import datetime,timezone
from pathlib import Path
root=Path(__file__).resolve().parent
def pair(index,items):
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
  for k,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[k]=f'/tmp/sharpstep-gs-phys-shard-{index+1}/{v}'
  for p,a in items:
    path=root/'cases'/f'{p}-{a}';path.mkdir(exist_ok=True,parents=True)
    if (path/'end.txt').exists():continue
    if (path/'start.txt').exists():raise FileExistsError(path)
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    (path/'start.txt').write_text(stamp()+'\n')
    with (path/'runtime.log').open('w') as log:
      subprocess.run(['taskset','-c',f'{26+2*index},{27+2*index}','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','target_system.py',str(p),a],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    (path/'end.txt').write_text(stamp()+'\n')
if __name__=='__main__':
  subprocess.run(['sha256sum','--quiet','-c','targeted.sha256'],cwd=root,check=True)
  jobs=json.loads((root/'target-design.json').read_text())['assignments']
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
    for f in [pool.submit(pair,i,jobs[i::2]) for i in range(2)]:f.result()
