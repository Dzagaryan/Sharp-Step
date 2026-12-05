"""Map eight prespecified archived F8 paths to explicitly reserved CPU cores."""
import argparse,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from common import HERE,LIVE,read
def run(cpu,rows,out):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    for row in rows:
        name='-'.join(row)
        if (out/'scores'/(name+'.json')).is_file():continue
        finished=LIVE/'cases'/name/'finished.txt'
        while not finished.exists():time.sleep(3)
        with (out/(name+'.log')).open('w') as f:
            subprocess.run(['taskset','-c',str(cpu),sys.executable,str(HERE/'score.py'),*row,'--out',str(out/'scores')],env=env,stdout=f,stderr=f,check=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE);a=a.parse_args()
    rows=[r for r in read(LIVE/'design.json')['order'] if r[2]=='F8']
    assert len(rows)==8
    with ThreadPoolExecutor(4) as ex:
        fs=[ex.submit(run,cpu,rows[i::4],a.out) for i,cpu in enumerate((23,25,27,29))]
        for f in fs:f.result()
