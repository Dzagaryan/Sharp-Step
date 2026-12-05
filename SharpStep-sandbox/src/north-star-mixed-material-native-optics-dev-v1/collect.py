from pathlib import Path
import json,os,time,subprocess
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent;src=R.parent/'north-star-mixed-material-native-dev-v1'
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
def worker(job):
    cpu,args=job
    for arm in ('P0','M0'):
        p=src/'cases'/('-'.join([*args,arm]))
        while not (p/'finished.txt').is_file():
            if (p/'failed.txt').exists():raise RuntimeError(p)
            time.sleep(2)
    subprocess.run(['taskset','-c',str(cpu),py,'-B','score.py',*args],cwd=R,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
if __name__=='__main__':
    d=json.loads((src/'design.json').read_text());pairs=sorted({tuple(k[:2]) for k in d['main_order']});assert len(pairs)==12
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,[(27 if i%2==0 else 29,p) for i,p in enumerate(pairs)]))
