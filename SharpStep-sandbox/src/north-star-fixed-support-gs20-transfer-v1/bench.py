"""Identical actual crop, all initially assigned queries and alternating method order."""
from pathlib import Path
from time import perf_counter_ns
import json,sys
import cv2,numpy as np
from evaluate import ORIGINAL,BASELINE,RUNS,source_queries,read
from support import SupportTracker
sys.path.insert(0,str(RUNS/'north-star-fixed-query-support-dev-v1'))
from check import construct,advance,bins
def run(out):
    cv2.setNumThreads(1);init={k:[] for k in ('lk','affine','fusion','support')};updates={k:[] for k in init}
    counts=[];chosen=[]
    for idx,clip in enumerate(s for s in read(ORIGINAL/'manifest.json')['clips'] if s['split']=='test'):
        prev=read(BASELINE/'canonical/scores'/(clip['clip_id']+'.json'))
        start=next(w['first'] for w in prev['windows'] if w['eligible'])
        with np.load(ORIGINAL/clip['frames']) as f:
            gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in f['blur_20ms'][start:start+12]]
            sharp=cv2.cvtColor(f['target'][start],cv2.COLOR_RGB2GRAY)
            points=source_queries(sharp,f['depth_z_m'][start])
        if idx==0:
            for k in init:advance(construct(k,gray[0],points[:4]),gray[1])
        counts.append(len(points));chosen.append((clip['clip_id'],start))
        ks=list(init);heads={}
        for k in ks[idx%4:]+ks[:idx%4]:
            t=perf_counter_ns();heads[k]=construct(k,gray[0],points);init[k].append((perf_counter_ns()-t)/1e6)
        for j in range(1,12):
            shift=(idx+j)%4
            for k in ks[shift:]+ks[:shift]:
                t=perf_counter_ns();advance(heads[k],gray[j]);updates[k].append((perf_counter_ns()-t)/1e6)
    data=dict(counts=counts,first_supported=chosen,init_ms=bins(init),update_ms=bins(updates),cpu_count=1)
    (out/'bench.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
