from shared import *
from concurrent.futures import ThreadPoolExecutor
import subprocess,fcntl,sys
def lane(cpus):
    stage=D/'test';design=stage/'design.json';spec=read(design)
    jobs=list(spec['clips']);np.random.default_rng(864912).shuffle(jobs)
    for c in jobs:
        path=stage/'runs'/c['clip_id'];path.mkdir(parents=True,exist_ok=True)
        with (path/'lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (path/'vision/audit.json').exists():continue
            cmd=['taskset','-c',cpus,'bash',str(D.parents[2]/'control_gs/run_single_sim.sh'),str(BASE/'closed-loop-cfa/native.py'),'--mode','mhc','--clip',c['clip_id'],'--output',str(path),'--design',str(design)]
            with (path/'sim.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            print(c['clip_id'],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(len(sys.argv)-1) as pool:list(pool.map(lane,sys.argv[1:]))
