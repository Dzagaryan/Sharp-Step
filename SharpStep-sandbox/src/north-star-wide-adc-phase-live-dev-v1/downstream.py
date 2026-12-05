from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys,time,subprocess,json,hashlib
R=Path(__file__).resolve().parent
D=json.loads((R/'design.json').read_text())
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
def work(item):
    j,(r,kind,a),repeat=item;cpu=2*(j%12);key='-'.join((r,kind,a))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if repeat:
        code="from audit import verify; import json,sys; print(json.dumps(verify('cases',*sys.argv[1:]),sort_keys=True,default=lambda x:x.item()))"
        out=subprocess.check_output(['taskset','-c',str(cpu),py,'-Bc',code,r,kind,a],cwd=R,env=env)
        data=(R/'cases-scores'/(key+'.json')).read_bytes();assert data==out,key
        return {'case':key,'sha':hashlib.sha256(out).hexdigest()}
    with (R/('audit-'+key+'.log')).open('w') as out:
        subprocess.run(['taskset','-c',str(cpu),py,'-Bu','audit.py','cases',r,kind,a],cwd=R,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    return {'case':key}
def main():
    repeat='--repeat' in sys.argv
    items=D['assignments'] if repeat else D['main_order']
    for row in D['assignments']:
        p=R/'cases'/'-'.join(row)
        while not (p/'finished.txt').is_file():
            if (p/'failed.txt').exists():raise RuntimeError(p)
            time.sleep(1)
    with ProcessPoolExecutor(12) as pool:
        data=list(pool.map(work,[(i,x,repeat) for i,x in enumerate(items)]))
    if repeat:(R/'repeat.json').write_text(json.dumps(data,indent=2)+'\n')
    print(len(data),'recomputed' if repeat else 'audited',flush=True)
if __name__=='__main__':main()
