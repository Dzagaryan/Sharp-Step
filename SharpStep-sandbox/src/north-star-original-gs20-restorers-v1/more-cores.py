"""Keep supplementary outputs private and atomically provide byte-identical route files to the main scorer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
owners={23:(0,['57','59','43','45']),27:(1,['58','60','44','46']),29:(0,['41','47','49']),31:(1,['42','48','50'])}
def main():
    pp={};logs=[];published=set()
    for core,(lane,ids) in owners.items():
        out=HERE/'parallel-net'/str(core);out.mkdir(parents=True,exist_ok=True)
        f=(out/'process.log').open('w');logs.append(f)
        env=os.environ|{'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
        args=['taskset','-c',str(core),sys.executable,str(HERE/'run.py'),'--group','net','--lane',str(lane),'--out',str(out),'--clips',*ids]
        pp[core]=subprocess.Popen(args,env=env,stdout=f,stderr=subprocess.STDOUT)
    while len(published)<14:
        for core,(_,ids) in owners.items():
            out=HERE/'parallel-net'/str(core)
            for key in ids:
                if key in published:continue
                src=out/'net'/(key+'.json');tim=out/'timings'/('net-'+key+'.json')
                if not tim.exists() or not src.exists():continue
                dest=HERE/'scores'/'net'/src.name
                try:os.link(src,dest)
                except FileExistsError:assert src.read_bytes()==dest.read_bytes()
                published.add(key);print(core,key,flush=True)
            if pp[core].poll() is not None:assert pp[core].returncode==0,(core,pp[core].returncode)
        if len(published)<14:time.sleep(1)
    for p in pp.values():assert p.wait()==0
    for f in logs:f.close()
if __name__=='__main__':main()
