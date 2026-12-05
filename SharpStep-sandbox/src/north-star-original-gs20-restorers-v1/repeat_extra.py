"""Use each released auxiliary core only after its primary trajectories have finished."""
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
jobs={23:(0,['57','59','43','45'],['55']),27:(1,['58','60','44','46'],['56']),29:(0,['41','47','49'],['51','53']),31:(1,['42','48','50'],['52','54'])}

def run(core):
    lane,prior,required=jobs[core]
    original=HERE/'parallel-net'/str(core)
    while not all((original/'timings'/('net-'+i+'.json')).exists() for i in prior):time.sleep(2)
    target=HERE/'repeated'/str(core);target.mkdir(parents=True,exist_ok=True)
    env=os.environ|{'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    for group,restrict in [('net',required)]+([('fast',[])] if core in (23,27) else []):
        args=['taskset','-c',str(core),sys.executable,'run.py','--group',group,'--lane',str(lane),'--out',str(target)]
        if restrict:args+=['--clips',*restrict]
        with (target/(group+'.log')).open('w') as f:subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        for path in (target/group).glob('*.json'):assert path.read_bytes()==(HERE/'scores'/group/path.name).read_bytes()
    if core==31:
        while len(list((HERE/'scores'/'net').glob('*.json')))<20:time.sleep(2)
        with (HERE/'verify.log').open('w') as f:subprocess.run(['taskset','-c','31',sys.executable,'verify.py'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    workers=[subprocess.Popen([sys.executable,__file__,str(core)]) for core in jobs] if len(sys.argv)==1 else []
    if not workers:run(int(sys.argv[1]))
    else:
        for w in workers:assert w.wait()==0
