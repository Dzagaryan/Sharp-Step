import concurrent.futures,subprocess,os,sys
from pathlib import Path
r=Path(__file__).resolve().parent
cpus=[int(x) for x in os.environ.get('SHARPSTEP_TRAIN_CPUS','20,22,24,26,28,30').split(',')]
py='/home/robotics/controlr-rsi-repro/venv/bin/python';env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(t):
 i,c=t;subprocess.run(['taskset','-c',str(c),py,'-B','prepare.py',str(i),str(len(cpus)),sys.argv[1]],cwd=r,env=env,check=True)
with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:list(pool.map(run,enumerate(cpus)))
