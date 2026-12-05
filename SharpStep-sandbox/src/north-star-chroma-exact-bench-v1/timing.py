"""Preassigned rotated, warmed, single-core raw-to-ready timings."""
import csv
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import fast_chroma as c
from audit import CACHE,REFS

def identity(x,ms):return x

def new_buffer(x,ms):return x.copy()

def w_ref(x,ms):return c.reference.filter_rgb(x,1000,ms)

def w_fast(x,ms):return c.photon.filter_rgb_exact(x,1000,ms)

def c_ref(x,ms):return c.reference.apply(x,ms,'C')

MET={'RAW':identity,'RAW-copy':new_buffer,'W-ref':w_ref,'W-fast':w_fast,'C-ref':c_ref,'C-fast':c.apply}

def summary(x):
    a=np.array(x,dtype='f8')
    return dict(n=len(a),median_ms=float(np.quantile(a,.5,method='inverted_cdf')),p95_ms=float(np.quantile(a,.95,method='inverted_cdf')),min_ms=float(a.min()),max_ms=float(a.max()))

def main():
    assert os.sched_getaffinity(0)=={24} and cv2.getNumThreads()==1
    pattern=np.full((216,384,3),127,dtype='u1')
    names=list(MET)
    for fn in MET.values():fn(pattern,8)
    rows=[];clock=time.perf_counter_ns
    for path in sorted(CACHE.glob('acquisition-confirm-*.npz')):
        with np.load(path) as z:raw={ms:z['raw'+str(ms)] for ms in (2,8)}
        for i in (0,17,34,51,68,85):
            for ms in (2,8):
                x=raw[ms][i];n=len(rows)//6%6
                produced={}
                for a in names[n:]+names[:n]:
                    op=MET[a]
                    start=clock();y=op(x,ms);elapsed=(clock()-start)/1e6
                    produced[a]=y;rows.append(dict(case=path.stem,frame=i,ms=ms,method=a,elapsed_ms=elapsed))
                assert produced['RAW'] is x and not np.shares_memory(produced['RAW-copy'],x)
                for pair in (('W-ref','W-fast'),('C-ref','C-fast'),('RAW','RAW-copy')):
                    np.testing.assert_array_equal(*(produced[a] for a in pair))
    assert len(rows)==864
    with (c.HERE/'timing.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    groups={}
    for group,ms in (('all',None),('GS2',2),('GS8',8)):
        group_rows=[r for r in rows if ms is None or r['ms']==ms]
        groups[group]={a:summary([r['elapsed_ms'] for r in group_rows if r['method']==a]) for a in names}
        bykey={}
        for r in group_rows:bykey.setdefault((r['case'],r['frame'],r['ms']),{})[r['method']]=r['elapsed_ms']
        closure=groups[group]
        closure['paired_median_C_saving_ms']=float(np.quantile([r['C-ref']-r['C-fast'] for r in bykey.values()],.5,method='inverted_cdf'))
        closure['marginal_p95_C_saving_ms']=closure['C-ref']['p95_ms']-closure['C-fast']['p95_ms']
        closure['marginal_p95_C_speed_ratio']=closure['C-ref']['p95_ms']/closure['C-fast']['p95_ms']
    cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    result=dict(cpu=cpu,core=24,opencv=cv2.__version__,numpy=np.__version__,shape=[216,384,3],groups=groups)
    (c.HERE/'timing.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(groups['all']))
if __name__=='__main__':main()
