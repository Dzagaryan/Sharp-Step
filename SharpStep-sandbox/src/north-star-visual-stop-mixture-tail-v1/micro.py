"""Counterbalanced timing and exact equivalence on every supplied optical observation."""
from pathlib import Path
import json
import os
import time
import cv2
import numpy as np
from optimized import FastMixtureDetector
from mixture import MixtureDetector,OLD
from offline import transformed

HERE=Path(__file__).resolve().parent;LIVE=HERE.parent/"north-star-visual-stop-mixture-live-v1"
def stats(ms):
    y=np.asarray(ms)
    return dict(n=len(y),p50=float(np.median(y)),p95=float(np.quantile(y,.95,method="inverted_cdf")),mean=float(np.mean(y)))

def check(y):
    if (y[0].track is None)!=(y[1].track is None):raise RuntimeError("Different tracking initialization")
    if y[0].track is not None:
        p,q=y[0].track,y[1].track
        assert p[:2]==q[:2] and np.array_equal(p[2],q[2])

def score(images,start,measure=False):
    pair=[MixtureDetector(),FastMixtureDetector()];timestamps=[[],[]];cpu=[[],[]];n=0
    for j,frame in enumerate(images):
        out=[None,None]
        for k in (((0,1) if (j+start)%2==0 else (1,0))):
            host=time.perf_counter_ns();clk=time.thread_time_ns()
            out[k]=pair[k](frame)
            tc=time.thread_time_ns()-clk;elapsed=time.perf_counter_ns()-host
            if measure:timestamps[k].append(elapsed*1e-6);cpu[k].append(tc*1e-6)
        assert out[0]==out[1],(j,out);check(pair);n+=1
    return n,timestamps,cpu

def load(p):
    with np.load(p/"vision/camera.npz") as f:return f["enhanced_rgb"]
if __name__=="__main__":
    assert os.sched_getaffinity(0)=={26};cv2.setNumThreads(1)
    warm=np.full((216,384,3),90,np.uint8);warm[80:125,152:225]=[23,215,23]
    score([warm]*20,0)
    total={"old":0,"negative":0,"live":0,"cold":0}
    for case in sorted((OLD/"cases").glob("*/finished.txt")):
        pix=load(case.parent);total["old"]+=score(pix,0)[0]
        if case.parent.name.endswith("-go"):
            for kind in ("brightness","outside_red","defocus","unseen"):
                total["negative"]+=score(transformed(pix,kind),0)[0]
    cold=np.zeros_like(warm);cold[70:130,130:210]=[215,23,23];total["cold"]=score([cold]*3,1)[0]
    stamp=[[],[]];cpu=[[],[]];paired={}
    for epoch in range(2):
        for ix,case in enumerate(sorted((LIVE/"cases").glob("*/finished.txt"))):
            n,h,c=score(load(case.parent),epoch+ix,True)
            if epoch==0:total["live"]+=n
            for k in (0,1):stamp[k].extend(h[k]);cpu[k].extend(c[k])
            paired.setdefault(case.parent.name,[]).append((np.asarray(h[0])-np.asarray(h[1])).tolist())
    assert total==dict(old=2142,negative=1224,live=2040,cold=3)
    out=dict(exact_outputs_and_tracking_state=total,affinity=sorted(os.sched_getaffinity(0)),timing_ms={l:dict(wall=stats(stamp[i]),thread_cpu=stats(cpu[i])) for i,l in enumerate(("original","fast"))},
        paired_saving_wall_ms=stats(np.asarray(stamp[0])-np.asarray(stamp[1])),paired_saving_thread_ms=stats(np.asarray(cpu[0])-np.asarray(cpu[1])),
        per_frame_median_host_saving_ms={k:np.mean(np.asarray(v),axis=0).tolist() for k,v in paired.items()})
    (HERE/"micro.json").write_text(json.dumps(out,indent=2)+"\n")
    print(total,out["timing_ms"],flush=True)
