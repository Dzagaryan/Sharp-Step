"""Pinned, single-thread full-RGB digital latency on the 144 registered inputs."""
import csv
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from operators import apply
from score import FULL,HERE,fp

def main():
    assert os.sched_getaffinity(0)=={24} and cv2.getNumThreads()==1
    methods=['W','C','D']
    for m in methods:apply(np.full((216,384,3),127,dtype='u1'),8,m)
    rows=[];clock=time.perf_counter_ns
    for path in sorted((FULL/'cache').glob('acquisition-confirm-*.npz')):
        scored=json.loads((HERE/'scores'/(path.stem+'.json')).read_text())['frames']
        with np.load(path) as z:raw={ms:z['raw'+str(ms)] for ms in (2,8)}
        for i in (0,17,34,51,68,85):
            for ms in (2,8):
                j=len(rows)//3%3
                for m in methods[j:]+methods[:j]:
                    x=raw[ms][i]
                    start=clock();y=apply(x,ms,m);elapsed=(clock()-start)/1e6
                    h=fp(y)
                    if m!='W':assert h==scored[i]['checks'][str(ms)][m]
                    rows.append(dict(route=path.stem,frame=i,ms=ms,method=m,elapsed_ms=elapsed,sha=h))
    assert len(rows)==432
    with (HERE/'timing.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))
    report=dict(cpu=cpu,affinity=sorted(os.sched_getaffinity(0)),opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),metrics={})
    for m in methods:
        x=np.array([r['elapsed_ms'] for r in rows if r['method']==m])
        report['metrics'][m]=dict(n=len(x),median_ms=float(np.quantile(x,.5,method='inverted_cdf')),p95_ms=float(np.quantile(x,.95,method='inverted_cdf')),min_ms=float(x.min()),max_ms=float(x.max()),under_camera_period=int((x<1000/30).sum()))
    (HERE/'timing.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()
