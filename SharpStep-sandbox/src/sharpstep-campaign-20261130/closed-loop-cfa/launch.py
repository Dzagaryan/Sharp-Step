from pathlib import Path
import fcntl,json,sys,subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from design import D
def lane(stage, cpus):
    design=D/stage/'design.json'
    spec=json.loads(design.read_text())
    jobs=[(c['clip_id'],m) for c in spec['clips'] for m in spec['arms']]
    np.random.default_rng(864912).shuffle(jobs)
    for k,m in jobs:
        path=D/stage/'runs'/k/m;path.mkdir(parents=True,exist_ok=True)
        with (path/'lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (path/'vision/audit.json').exists():continue
            cmd=['taskset','-c',cpus,'bash',str(D.parents[2]/'control_gs/run_single_sim.sh'),str(D/'native.py'),'--mode',m,'--clip',k,'--output',str(path),'--design',str(design)]
            with (path/'sim.log').open('a') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            print(k,m,cpus,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(len(sys.argv)-2) as pool:list(pool.map(lambda x:lane(sys.argv[1],x),sys.argv[2:]))
