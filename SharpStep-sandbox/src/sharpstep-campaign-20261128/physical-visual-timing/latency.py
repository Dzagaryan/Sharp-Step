"""Time the frozen live-input computation starting with decoded stereo luma, on one fixed CPU."""
import csv
import json
import os
import pickle
import platform
import time
import cv2
import numpy as np
from policy import HERE,CAMP,Camera,vector,segments,digest
from texture import descriptor,load,rectify
from octosense_replay import score_stereo

def measure():
    cv2.setNumThreads(1)
    spec=json.loads((HERE/"frozen.json").read_text())
    assert all(digest(HERE/k)==v for k,v in spec['sha256'].items())
    with (HERE/"frozen-vision.pkl").open("rb") as f:model=pickle.load(f)
    cases=[]
    for ride in ("calibration","holdout"):
        data,_,_=load(ride)
        _,maps,direction=rectify(data)
        for seg in segments(ride,range(6)):
            bank=[]
            for side in ("left","right"):
                with np.load(CAMP/"physical-restoration/observations"/f"{ride}-{side}-{seg.b}.npz") as z:bank.append(z['gray'])
            camera=Camera(seg,.010)
            for i in range(480):
                prior=camera.inbox(i)
                if i%10==0:cases.append((ride,seg,i,prior,bank[0][i//10],bank[1][i//10],maps,direction))
                camera.issue(i,1)
    orb=cv2.ORB_create(nfeatures=300)
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    rows=[]
    order=np.arange(len(cases))
    for trial in (-1,0,1,2):
        current=order[:24] if trial==-1 else np.random.default_rng(281126+trial).permutation(order)
        for idx in current:
            ride,seg,i,prior,l,r,maps,direction=cases[idx]
            t0=time.perf_counter_ns()
            left=cv2.remap(l,*maps[0],cv2.INTER_LINEAR)
            right=cv2.remap(r,*maps[1],cv2.INTER_LINEAR)
            score=score_stereo(left,right,orb,matcher,direction)
            tex=descriptor(left)
            t1=time.perf_counter_ns()
            result=model.predict(vector(seg,i,prior,"vision"))
            t2=time.perf_counter_ns()
            assert score==seg.quality[i,1] and np.array_equal(tex,seg.texture[i,1]) and np.isfinite(result).all()
            if trial>=0:
                rows.append(dict(ride=ride,block=seg.b,slot=i,repeat=trial,visual_ms=(t1-t0)/1e6,
                                 policy_ms=(t2-t1)/1e6,total_ms=(t2-t0)/1e6))
    with (HERE/"latency.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    output=dict(n=len(rows),affinity=sorted(os.sched_getaffinity(0)),platform=platform.platform(),
                cpu=next(x.split(":",1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")),timings={})
    for k in ("visual_ms","policy_ms","total_ms"):
        v=np.array([x[k] for x in rows])
        output["timings"][k]=dict(p50_p95_p99_max=np.quantile(v,[.5,.95,.99,1]).tolist(),
                                  fraction_within_10ms=float(np.mean(v<=10)),
                                  fraction_within_20ms=float(np.mean(v<=20)))
    (HERE/"latency.json").write_text(json.dumps(output,indent=2)+"\n")
    print(output,flush=True)

if __name__=="__main__":measure()
