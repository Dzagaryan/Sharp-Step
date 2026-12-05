from pathlib import Path
import hashlib
import os
import sys
import time
import zlib
import numpy as np
from devices import CLOCK,RAW

def worker(control,frames,features,filename):
    os.sched_setaffinity(0,{0,2})
    import cv2,torch
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"fast-restoration"))
    from processor import FastProcessor,photon,History
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    models={m:FastProcessor(m) for m in ("video","rgb")}
    scratch=np.memmap(filename,shape=(12,216,384,3),dtype="u1",mode="r+")
    random=np.random.default_rng(440).integers(0,255,size=(216,384,3),dtype="u1")
    for m,op in models.items():
        for k in range(3):
            op.process(random,50,20,float(k))
    control.send("ready")
    while True:
        job=control.recv()
        if job is None:
            return
        l,modes,point=job;rows=[]
        for model in models.values():
            model.h=History();model.center=None
        prev=None;valid=True;last_video=-1
        xy=np.array(point,dtype="f4").reshape(1,1,2)
        control.send("ready")
        for i,mode in enumerate(modes):
            payload=frames.recv_bytes();read=CLOCK()
            fid,ms,ready,entered=RAW.unpack_from(payload);assert i==fid
            raw=np.frombuffer(payload,dtype="u1",offset=RAW.size).reshape(216,384,3)
            if mode=="photon":
                output=photon.filter_rgb_exact(np.ascontiguousarray(raw),l,ms)
            else:
                proc=models[mode]
                if mode=="video" and i!=last_video+1:
                    proc.h=History()
                output=proc.process(raw,l,ms,float(i))
                if mode=="video":
                    last_video=i
            rgb_done=CLOCK()
            gray=cv2.cvtColor(output,cv2.COLOR_RGB2GRAY)
            if prev is not None and valid:
                params=dict(winSize=(15,15),maxLevel=2,criteria=(3,24,.01))
                q,fwd,_=cv2.calcOpticalFlowPyrLK(prev,gray,xy,None,**params)
                back,bck,_=cv2.calcOpticalFlowPyrLK(gray,prev,q,None,**params)
                valid=bool(fwd[0,0] and bck[0,0] and np.linalg.norm(back-xy)<2 and
                           (q>=[1,1]).all() and (q<=[382,214]).all())
                if valid:
                    xy=q
            prev=gray
            scratch[i]=output
            checksum=zlib.crc32(output)
            features.send((i,valid,xy[0,0].tolist(),checksum))
            rows.append(dict(i=i,read=read,done=rgb_done,feature=CLOCK(),valid=valid,xy=xy[0,0].tolist(),
                input_sha=hashlib.sha256(raw).hexdigest(),rgb_crc=checksum))
        control.send(rows)
