from setup import *
from concurrent.futures import ThreadPoolExecutor
import os,subprocess,sys
def run(lane,jobs):
    stage=sys.argv[1]
    for key,m in jobs:
        path=D/stage/'runs'/key/m;path.mkdir(parents=True,exist_ok=True)
        if (path/'vision/audit.json').exists():continue
        with (path/'sim.log').open('a') as log:
            cmd=['taskset','-c',f'{24+2*lane},{25+2*lane}','bash',str(D.parents[2]/'control_gs/run_single_sim.sh'),str(D/'native.py'),'--mode',m,'--clip',key,'--output',str(path),'--design',str(D/stage/'design.json')]
            o=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if o.returncode:raise RuntimeError(f'{key} {m}')
        print(key,m,flush=True)
if __name__=='__main__':
    d=read(D/sys.argv[1]/'design.json');alljobs=[(v['clip_id'],m) for v in d['clips'] for m in d['arms']]
    np.random.default_rng(945617 if sys.argv[1]=='dev' else 945618).shuffle(alljobs)
    with ThreadPoolExecutor(3) as pool:list(pool.map(lambda i:run(i,alljobs[i::3]),range(3)))
