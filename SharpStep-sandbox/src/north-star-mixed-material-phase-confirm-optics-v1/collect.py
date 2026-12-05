from pathlib import Path
import json,os,time,subprocess
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent;src=R.parent/'north-star-mixed-material-phase-confirm-v1'
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
def worker(job):
    cpu,args=job
    subprocess.run(['taskset','-c',str(cpu),py,'-B','score.py',*args],cwd=R,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
if __name__=='__main__':
    while not (src/'station-released-utc.txt').exists():time.sleep(8)
    d=json.loads((src/'design.json').read_text());rows=d['main_order']
    assert len(rows)==80==len({tuple(x) for x in rows}) and all((src/'cases'/'-'.join(x)/'finished.txt').is_file() for x in rows)
    pairs=sorted({tuple(k[:2]) for k in rows});assert len(pairs)==40
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,[(27 if i%2==0 else 29,p) for i,p in enumerate(pairs)]))
