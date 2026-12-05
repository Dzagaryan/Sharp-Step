"""Compare every physically relevant bit and record any shape-dependent OpenCV difference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from compact import ReferenceSupportTracker,CompactSupportTracker
from data import routes,load_route


class Comparison:
    def __init__(self):
        self.fields={}
        self.digest=hashlib.sha256()

    def add(self,field,a,b,step):
        a,b=np.asarray(a),np.asarray(b)
        assert a.shape==b.shape and a.dtype==b.dtype
        ref=np.ascontiguousarray(a).view('u1').reshape(-1,a.dtype.itemsize)
        alt=np.ascontiguousarray(b).view('u1').reshape(-1,b.dtype.itemsize)
        mismatch=np.any(ref!=alt,axis=1)
        self.digest.update(ref)
        self.digest.update(alt)
        s=self.fields.setdefault(field,dict(checked=0,different=0,max_abs=0.,first=None))
        s["checked"]+=a.size
        count=int(mismatch.sum())
        if count:
            s["different"]+=count
            diff=np.abs(a.ravel().astype(float)[mismatch]-b.ravel().astype(float)[mismatch])
            s["max_abs"]=max(s["max_abs"],float(np.max(diff)))
            if s['first'] is None:s['first']=[step,int(np.flatnonzero(mismatch)[0])]


def window(images,q):
    ref=ReferenceSupportTracker(images[0],q)
    fast=CompactSupportTracker(images[0],q)
    c=Comparison()
    c.add('original_indices',ref.indices,fast.indices,0)
    c.add('original_slots',ref.slot,fast.source_rows[fast.slot],0)
    c.add('design',ref.design,fast.design,0)
    c.add('spatial',ref.spatial,fast.spatial,0)
    same=0
    for i,image in enumerate(images[1:],1):
        t,a=ref.strong.translation,ref.strong.affine
        same+=int(len(q)>0 and t.valid.any() and a.valid.any() and t.xy.tobytes()==a.xy.tobytes())
        rx,rv,rd=ref.advance(image);fx,fv,fd=fast.advance(image)
        c.add('result',rx,fx,i);c.add('valid',rv,fv,i)
        for key in rd:
            c.add(key,rd[key][fast.source_rows] if key=='features' else rd[key],fd[key],i)
        c.add('last',ref.last[fast.source_rows],fast.last,i)
        c.add('alive',ref.alive[fast.source_rows],fast.alive,i)
    return dict(query=len(q),detected=fast.detected_count,kept=len(fast.source_rows)-len(q),updates=len(images)-1,
                forward_backward_shareable=same,fields=c.fields,trace=c.digest.hexdigest())


def lane(args):
    cpu,jobs,out=args
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    for group,name in jobs:
        rows=[]
        for first,images,q in load_route(group,name):
            rows.append(dict(first=first,single=window(images,q[:1]),dense=window(images,q)))
        (out/(name+".json")).write_text(json.dumps(rows,sort_keys=True,separators=(',',':'))+"\n")


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='24')
    p.add_argument('--remaining',action='store_true');p.add_argument('--names',nargs='+')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cpus=list(map(int,a.cpus.split(',')))
    jobs=[(g,r) for g,r in routes() if (not a.names or r in a.names) and
          (not a.remaining or not (a.out/(r+'.json')).exists())]
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        list(pool.map(lane,[(cpu,jobs[i::len(cpus)],a.out) for i,cpu in enumerate(cpus)]))
    black=np.zeros((32,48),np.uint8)
    synthetic={}
    for name,q in [('empty',[]),('flat_one',[[10,10]]),('flat_border',[[0,0],[10,10],[10,10]])]:
        synthetic[name]=window([black,black,black],np.array(q,np.float32).reshape(-1,2))
    (a.out/'synthetic.json').write_text(json.dumps(synthetic,sort_keys=True,separators=(',',':'))+"\n")


if __name__=='__main__': main()

