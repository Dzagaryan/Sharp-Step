import concurrent.futures,json,os,subprocess,sys
from pathlib import Path
r=Path(__file__).resolve().parent;d=json.loads((r/'design.json').read_text())
cpus=[int(x) for x in os.environ.get('SHARPSTEP_VALIDATION_CPUS','20,22,24,26,28,30').split(',')]
mode=sys.argv[1]
if mode=='validation':keys=d[mode]
elif mode=='test' and json.loads((r/'gate.json').read_text())['open_test']:keys=[str(i) for i in range(51,61)]
else:raise ValueError('Unregistered split')
subprocess.run(['sha256sum','--quiet','-c','trained.sha256'],check=True)
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def lane(i):
 for k in keys[i::len(cpus)]:subprocess.run(['taskset','-c',str(cpus[i]),'/home/robotics/controlr-rsi-repro/venv/bin/python','-B','evaluate.py',k],cwd=r,env=env,check=True)
with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:list(pool.map(lane,range(len(cpus))))
