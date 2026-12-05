import argparse,json,time,os,subprocess,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;N=H.parent/'north-star-wide-adc-fixed-post-dev-v1'
def run(job):
    row,out,cpu=job;name='-'.join(row);case=N/'cases'/name
    while not (case/'finished.txt').exists():
        if (case/'failed.txt').exists():raise RuntimeError(case)
        time.sleep(2)
    os.sched_setaffinity(0,{cpu});subprocess.run([sys.executable,str(H/'measure_fixed.py'),*row,'--out',str(out/'records'/(name+'.json'))],check=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cpus',default='25');a.add_argument('--out',type=Path,default=H);args=a.parse_args();cpus=[int(v) for v in args.cpus.split(',')]
    d=json.loads((N/'design.json').read_text());jobs=d['assignments']
    with ProcessPoolExecutor(len(cpus)) as pool:list(pool.map(run,[(row,args.out.resolve(),cpus[i%len(cpus)]) for i,row in enumerate(jobs)]))
