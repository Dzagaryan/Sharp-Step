"""Не воздействует на станцию 0–22. Повтор пишет в независимую группу каталогов."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,subprocess,sys,time
H=Path(__file__).resolve().parent
d=json.loads((H/'design.json').read_text())
def job(lane,repeat):
    cpu=(26,28,30)[lane]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    out=H/('checked' if repeat else 'scores')
    for rid,arm in d['assignments'][lane::3]:
        p=H/'cases'/f'{rid}-{arm}'
        while not (p/'finished.txt').exists():
            if (p/'failed.txt').exists():raise RuntimeError(p)
            time.sleep(.5)
        with (H/(('check-' if repeat else 'audit-')+p.name+'.log')).open('w') as log:
            subprocess.run(['taskset','-c',str(cpu),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-B',str(H/'audit_case.py'),'cases',rid,arm,str(out)],cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if repeat:assert (out/(p.name+'.json')).read_bytes()==(H/'scores'/(p.name+'.json')).read_bytes()
if __name__=='__main__':
    for repeated in (False,True):
        with ThreadPoolExecutor(3) as ex:list(ex.map(lambda i:job(i,repeated),range(3)))
