"""Existing Go2 50-Hz actor and unchanged center-to-12D receiver, with frozen camera frontends."""
from pathlib import Path
import ctypes
import json
import multiprocessing as mp
import os
import sys
import tarfile
import tempfile
import time
import zlib
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EP=HERE.parents[2]/'mosaic-fusion/endpoint'
sys.path.insert(0,str(EP))
import experiment as old
from scoring import score

def pin(c):
    os.sched_setaffinity(0,{c})
    for p in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(p.name),{c})
        except ProcessLookupError:pass

def publisher(*args):
    old.cpu=lambda *_:pin(18)
    old.publisher(*args)

def sink(*args):
    old.cpu=lambda *_:pin(23)
    old.sink(*args)

def raw12(data):
    q=np.frombuffer(data,'u1').reshape(-1,3)
    v=np.empty(q.shape[0]*2,'u2')
    v[::2]=(q[:,0].astype('u2')<<4)|(q[:,2]&15)
    v[1::2]=(q[:,1].astype('u2')<<4)|(q[:,2]>>4)
    return v.reshape(216,384)

def image(jobs,status,rawpipe,features,share,bundle):
    sys.path.insert(0,bundle)
    from camera_residual import CameraResidual,configure_cpu
    from camera_residual.operator import parent
    configure_cpu(1);buf=np.frombuffer(share,'u1').reshape(old.RSH)
    status.send('started')
    while True:
        job=jobs.recv()
        if job is None:return
        l,ms,tag=job;quota,mode=tag.split('-');pin(22 if quota=='1E' else 10)
        state=parent('train') if mode=='parent' else CameraResidual('train','frozen' if mode=='original' else 'optimized')
        rules=[];point=None;tracker=None
        status.send('ready')
        for f in range(12):
            data=rawpipe.recv_bytes();enter=old.NOW()
            i,center,cut,n_imu,release=old.CAM.unpack_from(data);assert i==f
            raw=memoryview(data)[old.CAM.size+n_imu:];assert len(raw)==124416
            code=raw12(raw)
            if f==0:
                assert old.packed(code)==raw
                raw8=old.unpack(raw,'csi2',128,3968);point=old.select(old.to8(old.mhc(raw8)))
                if point is not None:tracker=old.Tracker(point,'recover_group')
            rgb=state.process(code,center,l,ms);done=old.NOW()
            ok,xy=tracker.process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)) if tracker is not None else (False,np.zeros(2))
            buf[0,i]=rgb;crc=zlib.crc32(rgb);features.send((i,0,bool(ok),xy.tolist(),crc));feature=old.NOW()
            rules.append(dict(i=i,slot=0,read=enter,rgb=done,feature=feature,ok=bool(ok),xy=xy.tolist(),crc=crc,raw_crc=zlib.crc32(raw)))
        status.send((None if point is None else point.tolist(),rules))

def main():
    while len(list((HERE/'records').glob('*.json')))<24:time.sleep(1)
    ctx=mp.get_context('spawn');cv2.setNumThreads(1);torch.set_num_threads(1);pin(6)
    with tempfile.TemporaryDirectory() as bundle:
        with tarfile.open(HERE.parent/'camera-residual-cpu.tar.gz') as arc:arc.extractall(bundle,filter='data')
        share=ctx.RawArray(ctypes.c_uint8,int(np.prod(old.RSH)));buf=np.frombuffer(share,'u1').reshape(old.RSH)
        frames,rawsend=ctx.Pipe(False);feat,fsend=ctx.Pipe(False);commands,csend=ctx.Pipe(False)
        src=old.make(ctx,publisher,rawsend);worker=old.make(ctx,image,frames,fsend,share,bundle);receiver=old.make(ctx,sink,commands)
        model=old.actor();tracker=old.TimedReports(feat);assert worker[1].recv()=='started'
        order=[(m,s) for m in old.IDS for s in (38,98)]
        np.random.default_rng(1161021).shuffle(order)
        try:
            for j,(key,start) in enumerate(order):
                for h in range(2):
                    quota=('1E','1P')[(j+h)%2]
                    for i in range(3):
                        tag=quota+'-'+('parent','original','optimized')[(j+h+i)%3]
                        p=HERE/'motor'/key/f'{start}-{tag}.json'
                        if p.is_file():continue
                        rec=old.single((src,worker,receiver,tracker,csend),model,buf,key,start,50,20,2,tag)
                        rec['frames']=score(rec,buf);rec['cpu']=dict(actor=6,publisher=18,sink=23,imaging=(22 if quota=='1E' else 10))
                        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(p)
                print(j+1,len(order),key,start,flush=True)
        finally:
            for send,_,_ in (src,worker,receiver):send.send(None)
            for _,_,proc in (src,worker,receiver):proc.join(6)
if __name__=='__main__':main()
