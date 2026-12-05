"""Measure the same unmodified four full calls for the first query of each of the twelve paths."""
import json,sys
from pathlib import Path
from time import perf_counter_ns
import cv2,numpy as np
from check import bins,construct,advance
from score import RUNS,SETS,read,measure

def run(out):
    cv2.setNumThreads(1)
    kinds=('lk','affine','fusion','support');timing={k:[] for k in kinds};init={k:[] for k in kinds}
    native,old,arm=SETS['fusion'];measure.NATIVE=RUNS/native
    for i in range(1,13):
        name=f'fusion-confirm-{i:02d}';w=read(RUNS/old/'scores'/(name+'.json'))['windows'][0]
        g,_=measure.load(name,arm);q=measure.projection(g,0,np.asarray(w['world_xyz'][:1]))[0]
        gray=g['gray']['post'][:12]
        if i==1:
            for k in kinds:advance(construct(k,gray[0],q),gray[1])
        heads={}
        for k in kinds:
            t=perf_counter_ns();heads[k]=construct(k,gray[0],q);init[k].append((perf_counter_ns()-t)/1e6)
        for j in range(1,12):
            at=(i+j)%len(kinds)
            for k in kinds[at:]+kinds[:at]:
                t=perf_counter_ns();advance(heads[k],gray[j]);timing[k].append((perf_counter_ns()-t)/1e6)
    (out/'bench-single.json').write_text(json.dumps(dict(init_ms=bins(init),update_ms=bins(timing),units='ms, one query, one E core'),indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
