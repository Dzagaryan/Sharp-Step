import argparse
from concurrent.futures import ProcessPoolExecutor
import json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/'north-star-wide-adc-phase-live-dev-v1'
def collect(job):
    row,folder,out,cpu=job;name='-'.join(row);case=folder/name;target=out/'records'/(name+'.json');target.parent.mkdir(exist_ok=True,parents=True)
    while not (case/'finished.txt').exists():time.sleep(2)
    os.sched_setaffinity(0,{cpu})
    subprocess.run([sys.executable,str(HERE/'measure.py'),*row,'--cases',str(folder),'--out',str(target)],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--extension',action='store_true')
    p.add_argument('--out',type=Path,default=HERE);p.add_argument('--cpus',default='24,25');p.add_argument('--cases',type=Path,default=NATIVE/'cases')
    a=p.parse_args();d=json.loads((NATIVE/'design.json').read_text());work=d['pilot'] if a.pilot else (d['main_order'] if a.extension else d['pilot']+d['main_order'])
    cpus=list(map(int,a.cpus.split(',')))
    with ProcessPoolExecutor(len(cpus)) as pool:list(pool.map(collect,[(r,a.cases.resolve(),a.out.resolve(),cpus[i%len(cpus)]) for i,r in enumerate(work)]))
