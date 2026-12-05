import os
from pathlib import Path
import subprocess
import sys
here=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here;out.mkdir(parents=True,exist_ok=True)
cores=[0,2,4,6,8,10,12,14,16,17]
env=os.environ|{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
workers=[]
for i,c in enumerate(cores,41):
    f=(out/('task-'+str(i)+'.log')).open('w')
    cmd=['taskset','-c',str(c),sys.executable,str(here/'trial.py'),str(i),'--out',str(out)]
    workers.append((subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT),f))
for p,f in workers:
    if p.wait()!=0:raise RuntimeError(f.name)
    f.close()
