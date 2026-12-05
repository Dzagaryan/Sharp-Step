import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())

def score(item):
    tag,mode,cpu=item
    if mode=='wide_closed':
        path=ROOT/'cases'/f'{tag}-base'
        while not (path/'end.txt').exists():
            if (path/'failure.txt').exists():raise RuntimeError(f'Native failure {path}')
            time.sleep(2)
    subprocess.run(['taskset','-c',str(cpu),sys.executable,str(ROOT/'camera_audit.py'),tag,mode],check=True)
    print(tag,mode,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cpus',nargs='+',required=True,type=int);ap.add_argument('--modes',nargs='+',choices=('old','wide_fixed','wide_closed'),default=['old','wide_fixed','wide_closed'])
    a=ap.parse_args()
    queue=[(j[0],m) for j in D['assignments'] for m in a.modes]
    def lane(i):
        for tag,m in queue[i::len(a.cpus)]:score((tag,m,a.cpus[i]))
    with concurrent.futures.ThreadPoolExecutor(len(a.cpus)) as pool:
        for f in [pool.submit(lane,i) for i in range(len(a.cpus))]:f.result()
