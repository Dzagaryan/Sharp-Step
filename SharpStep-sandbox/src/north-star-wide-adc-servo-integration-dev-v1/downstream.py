from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,sys,time,subprocess,json
R=Path(__file__).resolve().parent
D=json.loads((R/'design.json').read_text())
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
def run(job):
    cpu,args,log=job
    with (R/(log+'.log')).open('w') as out:
        subprocess.run(['taskset','-c',str(cpu),py,'-Bu',*args],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=out,stderr=subprocess.STDOUT,check=True)
def main():
    for r,a in D['main_order']:
        p=R/'cases'/f'{r}-{a}'
        while not (p/'finished.txt').exists():
            if (p/'failed.txt').exists():raise RuntimeError(p)
            time.sleep(1)
    print('12 native streams done; starting isolation of archived audits',flush=True)
    tasks=[(cpu,['audit.py','cases',r,a],'audit-'+r+'-'+a) for (r,a),cpu in zip(D['main_order'],[0,2,4,6,8,10,12,14,16,18],strict=True)]
    with ThreadPoolExecutor(10) as pool:list(pool.map(run,tasks))
    tasks=[(2*i,['target_tracks.py',r['clip_id']],'tracks-'+r['clip_id']) for i,r in enumerate(D['clips'])]
    with ThreadPoolExecutor(3) as pool:list(pool.map(run,tasks))
if __name__=='__main__':main()
