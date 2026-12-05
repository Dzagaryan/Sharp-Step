"""Real video properties and one-core paired timings on fixed full-size images."""
import argparse,hashlib,json,sys,gc
from pathlib import Path
from time import perf_counter_ns
import cv2
import numpy as np
from support import SupportTracker,WEIGHTS,FusionTracker
from tracker import PointTracker
from score import RUNS,SETS,read,measure

def construct(kind,img,q):
    if kind=='support':return SupportTracker(img,q)
    if kind=='fusion':return FusionTracker(img,q,WEIGHTS)
    return PointTracker(img,q,affine=kind=='affine')
def advance(t,image):
    p=t.advance(image)
    return p[0],p[1]
def bins(rows):
    return {k:dict(p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),maximum=float(np.max(v)),n=len(v)) for k,v in rows.items()}
def experiment(out):
    cv2.setNumThreads(1);records={};test=[];counts=[]
    kinds=['lk','affine','fusion','support'];times={k:[] for k in kinds};init={k:[] for k in kinds}
    source,previous,arm=SETS['fusion'];measure.NATIVE=RUNS/source
    for idx in range(1,13):
        rid=f'fusion-confirm-{idx:02d}'
        r=read(RUNS/previous/'scores'/(rid+'.json'))['windows'][0]
        g,_=measure.load(rid,arm)
        q=measure.projection(g,0,np.array(r['world_xyz']))[0].astype(np.float32)
        seq=g['gray']['post'][:12];counts.append(len(q))
        if idx==1:
            warmq=q[:8]
            for k in kinds:advance(construct(k,seq[0],warmq),seq[1])
        trackers={}
        for k in kinds[idx%4:]+kinds[:idx%4]:
            start=perf_counter_ns();trackers[k]=construct(k,seq[0],q)
            init[k].append((perf_counter_ns()-start)/1e6)
        for i in range(1,12):
            rot=(idx+i)%4
            for k in kinds[rot:]+kinds[:rot]:
                start=perf_counter_ns();advance(trackers[k],seq[i]);times[k].append((perf_counter_ns()-start)/1e6)
        if idx in (1,12):
            # Check actual singleton, unrelated/deleted queries and duplicate-query invariance on all frames.
            i=0;solo=SupportTracker(seq[0],q[:1])
            batch=SupportTracker(seq[0],np.concatenate((q[::-1],q[:1])))
            original=SupportTracker(seq[0],q);modified=SupportTracker(seq[0],q)
            maxerr=0.;prefix=hashlib.sha256();equal=0
            for frame,gray in enumerate(seq[1:],1):
                a,alive=advance(solo,gray);b,bb=advance(batch,gray);c,cc=advance(original,gray)
                before=gray if frame<=6 else 255-gray
                alt,valid=advance(modified,before)
                for point,ok in ((b[-1],bb[-1]),(b[len(q)-1],bb[len(q)-1]),(c[0],cc[0])):
                    maxerr=max(maxerr,float(np.max(abs(point-a[0]))))
                    assert alive[0]==ok and np.allclose(a[0],point,rtol=0,atol=1e-5)
                if frame<=6:
                    np.testing.assert_array_equal(alt,c);np.testing.assert_array_equal(valid,cc)
                    prefix.update(c.tobytes()+cc.tobytes());equal+=1
            test.append(dict(route=rid,unchanged_past=equal,singleton_max_px=maxerr,prefix_sha=prefix.hexdigest()))
    out.mkdir(exist_ok=True,parents=True)
    (out/'behavior.json').write_text(json.dumps(test,indent=2)+'\n')
    (out/'bench.json').write_text(json.dumps(dict(cores=1,counts=counts,init_ms=bins(init),update_ms=bins(times),updates_per_method=sum([11]*12),source='first window, post only'),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);experiment(p.parse_args().out)
