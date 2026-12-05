"""Independent optional FDs. One shared image transaction exclusively owns the memory slot."""
import json
import os
from pathlib import Path
import sys
import time

def run(filename,readfd,writefd):
    os.sched_setaffinity(0,{12,14})
    import numpy as np
    from decoder import Fast,features,core_predict,add_patches,ex,CENTERS,H,W,torch
    from trees import FixedTrees
    from visual_servo import ServoVision
    torch.set_num_threads(2)
    fast=Fast();fast.load_selector()
    fast.selector=FixedTrees(fast.selector);fast.reg=FixedTrees(fast.reg)
    bank=np.memmap(filename,dtype='u1',mode='r+',shape=(4,H,W,3))
    rx=os.fdopen(readfd,"rb")
    def send(obj):os.write(writefd,(json.dumps(obj)+"\n").encode())
    def execute(raw,previous,base,pose):
        tr=ex.paths(pose,CENTERS)
        g=fast.selector.predict(features(raw,previous,base,tr))
        ids=np.flatnonzero(g>0)
        ids=ids[np.argsort(-g[ids],kind='stable')[:12]]
        if len(ids):
            p=core_predict(fast.net,fast.reg,raw,base,tr,ids,halo=True)
            out=add_patches(base,ids,p)
        else:out=base
        return out,len(ids)
    rng=np.random.default_rng(119829);raw=rng.integers(12,240,(H,W,3),dtype='u1')
    prev=np.roll(raw,1,axis=1);base=raw.copy()
    pose=(np.linspace(-.01,.01,5)[:,None]*[[.03,.02,0,.5,-.7,1.2]]).astype('f4')
    warm=[]
    for j in range(3):
        st=time.perf_counter_ns();out,k=execute(raw,prev,base,pose)
        ServoVision.find_box(out);warm.append([(time.perf_counter_ns()-st)/1e6,k])
    send(dict(ready=True,warm=warm,affinity=sorted(os.sched_getaffinity(0))))
    while True:
        packet=rx.readline()
        if not packet:break
        msg=json.loads(packet)
        if msg.get('close'):break
        st=time.perf_counter_ns()
        out,k=execute(bank[0],bank[1],bank[2],np.array(msg['pose'],dtype='f4'))
        u=ServoVision.find_box(out)
        np.copyto(bank[3],out)
        done=time.perf_counter_ns()
        send(dict(i=msg['i'],worker_start_ns=st,worker_done_ns=done,u=u,tiles=k))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
