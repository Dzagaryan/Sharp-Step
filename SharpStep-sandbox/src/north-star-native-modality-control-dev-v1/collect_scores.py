import os,sys,time,subprocess,argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent
def work(job):
    row,cpu,out=job;d=H/'cases'/'-'.join(row)
    while not (d/'finished.txt').is_file():
        if (d/'failed.txt').exists():raise RuntimeError(d)
        time.sleep(1)
    os.sched_setaffinity(0,{cpu})
    subprocess.run([sys.executable,str(H/'audit_case.py'),'cases',*row,str(out/'scores')],check=True,stdout=subprocess.DEVNULL)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['pilot','prospective']);a.add_argument('--out',type=Path,default=H);a.add_argument('--cpus',default='24,25')
    v=a.parse_args();d=json.loads((H/'design.json').read_text());jobs=d[v.stage];cpus=[int(y) for y in v.cpus.split(',')]
    with ProcessPoolExecutor(len(cpus)) as pool:list(pool.map(work,[(r,cpus[i%len(cpus)],v.out.resolve()) for i,r in enumerate(jobs)]))
    for i,route in enumerate(sorted(set(r[0] for r in jobs))):
        subprocess.run(['taskset','-c',str(cpus[i%len(cpus)]),sys.executable,str(H/'static_score.py'),route,'--out',str(v.out.resolve()/'static'/(route+'.json'))],check=True)
