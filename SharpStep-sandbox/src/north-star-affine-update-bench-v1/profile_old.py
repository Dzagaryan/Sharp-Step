import os,time
from unittest.mock import patch
import cv2,numpy as np
from data import H,Stock,dataset,write
if __name__=='__main__':
    os.sched_setaffinity(0,{31});cv2.setNumThreads(1);source=[s for s in dataset() if s['arm']=='F8']
    cost={};count={}
    def wrapper(k,fn):
        def go(*a,**kw):
            t=time.perf_counter_ns()
            try:return fn(*a,**kw)
            finally:cost[k]+=time.perf_counter_ns()-t;count[k]+=1
        return go
    rows=[]
    for r in source:
        cost={'ECC':0,'LK':0};count={k:0 for k in cost};model=Stock.PointTracker(r['gray'][0],r['xy']);whole=0
        with patch.object(cv2,'findTransformECC',wrapper('ECC',cv2.findTransformECC)),patch.object(cv2,'calcOpticalFlowPyrLK',wrapper('LK',cv2.calcOpticalFlowPyrLK)):
            for image in r['gray'][1:]:
                t=time.perf_counter_ns();model.advance(image);whole+=time.perf_counter_ns()-t
        rows.append(dict(clip=r['clip'],n=len(r['xy']),wall_ms=whole/1e6,cost_ms={k:v/1e6 for k,v in cost.items()},calls=count))
    write(H/'profile.json',rows)
