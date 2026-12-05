from pathlib import Path
import os,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent;out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here;out.mkdir(exist_ok=True,parents=True)
cache=Path(tempfile.mkdtemp(prefix='sharpstep-observedlight-'));(out/'cache-root.txt').write_text(str(cache)+'\n')
cores=[0,2,4,6,8,10,12,14,16,17]
keys=['bridge-01','bridge-02','bridge-03','bridge-04']+[f'{i:02d}' for i in range(1,9)]
env=os.environ|{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
def lane(t):
    i,core=t
    for k in keys[i::len(cores)]:
        with (out/(k+'.log')).open('w') as f:subprocess.run(['taskset','-c',str(core),sys.executable,str(here/'generate.py'),k,'--out',str(out),'--cache',str(cache)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
with ThreadPoolExecutor(max_workers=len(cores)) as pool:list(pool.map(lane,enumerate(cores)))
