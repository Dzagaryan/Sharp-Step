"""Paired one-core timings on frozen full-resolution input arrays; no disk inside timed calls."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter_ns,sleep

import cv2
import numpy as np
from compact import ReferenceSupportTracker,CompactSupportTracker
from data import RUNS,load_route,routes


def measure(out,reverse):
    cv2.setNumThreads(1)
    cases=[(name,next(load_route(group,name))) for group,name in routes()]
    classes={"reference":ReferenceSupportTracker,"compact":CompactSupportTracker}
    samples=defaultdict(list)
    records=[]
    _,(_,frames,points)=cases[0]
    for queries in (points[:1],points):
        for constructor in classes.values():
            constructor(frames[0],queries).advance(frames[1])
    for i,(route,(_,frames,points)) in enumerate(cases):
        for mode,q in (("single",points[:1]),("dense",points)):
            heads={}
            order=list(classes)
            if (i+reverse)%2:order.reverse()
            for method in order:
                t=perf_counter_ns();heads[method]=classes[method](frames[0],q);dt=(perf_counter_ns()-t)/1e6
                samples[mode,method,"init"].append(dt)
                records.append([route,mode,len(q),method,0,dt])
            for j,img in enumerate(frames[1:],1):
                for method in order[::-1] if j%2 else order:
                    t=perf_counter_ns();result=heads[method].advance(img);dt=(perf_counter_ns()-t)/1e6
                    samples[mode,method,"update"].append(dt)
                    records.append([route,mode,len(q),method,j,dt])
                    del result
    summary={}
    for (mode,method,stage),v in samples.items():
        summary.setdefault(mode,{}).setdefault(method,{})[stage]=dict(n=len(v),p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),max=max(v))
    out.write_text(json.dumps(dict(cpu=sorted(os.sched_getaffinity(0)),opencv=cv2.__version__,units="ms",
                                   summary=summary,rows=records),indent=1)+"\n")


def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--station",action="store_true");p.add_argument("--reverse",type=int,choices=(0,1),default=0)
    a=p.parse_args();os.sched_setaffinity(0,{a.cpu})
    if a.station:
        released=RUNS/"north-star-full-photon-point-budget-v1/station-end.txt"
        while not released.is_file():sleep(1)
    ctx=(RUNS/"north-star-window-live-v1/station.lock").open('a') if a.station else nullcontext(None)
    with ctx as lock:
        if lock is not None:fcntl.flock(lock,fcntl.LOCK_EX)
        measure(a.output,a.reverse)


if __name__=="__main__":main()

