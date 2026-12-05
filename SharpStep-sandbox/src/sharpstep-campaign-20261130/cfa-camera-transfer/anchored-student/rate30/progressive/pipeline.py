"""Publish real full base/revision RGB through an independent CRC relay before actor use."""
from pathlib import Path
import ctypes
import json
import multiprocessing as mp
import os
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import zlib
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
# This file must have a unique import name for the historical experiment loader.
import importlib.util
def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
motor=load_file('same_archived_receiver',HERE.parent/'motor.py')
old=motor.old;score=motor.score
H,W=216,384

def pin(cores):
    cores=set(cores);os.sched_setaffinity(0,cores)
    for p in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(p.name),cores)
        except ProcessLookupError:pass

def publisher(*args):
    old.cpu=lambda *_:pin([18]);old.publisher(*args)

def sink(*args):
    old.cpu=lambda *_:pin([23]);old.sink(*args)

def relay(queue,out,share):
    pin([19]);buf=np.frombuffer(share,'u1').reshape(old.RSH)
    while True:
        packet=queue.recv()
        if packet is None:return
        i,slot,ok,xy,crc=packet
        if zlib.crc32(buf[slot,i])!=crc:raise RuntimeError('independent full RGB CRC mismatch')
        out.send(packet)

class Counted(old.TimedReports):
    def __init__(self,reader,count):
        self.counter=count;super().__init__(reader)
    def finish(self,unused):
        super().finish(self.counter.recv())

def revise(rx,ack,feature,share,raw_share,flow_share,newest,bundle,lock):
    pin([8]);sys.path.insert(0,bundle)
    from camera_residual import CameraResidual,configure_cpu
    from camera_residual.operator import GRID
    configure_cpu(1);buf=np.frombuffer(share,'u1').reshape(old.RSH);codes=np.frombuffer(raw_share,'u2').reshape(12,H,W)
    flows=np.frombuffer(flow_share,'f4').reshape(12,H//2,W//2,2)
    delivered=CameraResidual('train','optimized')
    while True:
        setup=rx.recv()
        if setup is None:return
        l,ms=setup
        delivered.reset();op=delivered.stream
        # The producer has already computed the parent once for this frame.
        given=SimpleNamespace(history=SimpleNamespace(coords=None),current=None)
        given.process=lambda *_:given.current;op.base=given
        track=None;last=-2;reports=[];skips=[];ack.send('ready')
        for _ in range(12):
            i,center,read,release,point,crc=rx.recv();base=buf[0,i]
            if i==0 and point is not None:track=old.Tracker(np.asarray(point),'recover_group')
            def stale():return newest.value>i or old.NOW()>=release+round(1e9/30)
            active=not stale()
            if active:
                if last!=i-1:op.previous=None
                given.current=base
                given.history.coords=GRID+2*cv2.resize(flows[i],(W,H),interpolation=cv2.INTER_LINEAR) if i else GRID
                rgb=delivered.process(codes[i],center,l,ms);last=i
            else:
                rgb=base;last=-2
            done=old.NOW()
            ok,xy=track.process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)) if track is not None else (False,np.zeros(2))
            if active and not stale():
                buf[1,i]=rgb;check=zlib.crc32(rgb)
                with lock:feature.send((i,1,bool(ok),xy.tolist(),check))
                reports.append(dict(i=i,slot=1,read=read,rgb=done,feature=old.NOW(),ok=bool(ok),xy=xy.tolist(),crc=check,raw_crc=crc))
            else:
                skips.append(dict(i=i,reason='overtaken' if newest.value>i else 'next_raw_due',computed=active,done=done,release=release))
        ack.send((reports,skips))

class CachedFlow:
    def __init__(self,src):self.src=src;self.last=None
    def calc(self,*args):
        self.last=self.src.calc(*args);return self.last

def image(jobs,status,rawpipe,feature,share,raw_share,flow_share,newest,tx,ack,counter,extra_info,bundle,lock):
    sys.path.insert(0,bundle)
    from camera_residual import configure_cpu
    from camera_residual.operator import parent
    buf=np.frombuffer(share,'u1').reshape(old.RSH);codes=np.frombuffer(raw_share,'u2').reshape(12,H,W)
    flows=np.frombuffer(flow_share,'f4').reshape(12,H//2,W//2,2)
    status.send('started')
    while True:
        case=jobs.recv()
        if case is None:
            tx.send(None);return
        l,ms,tag=case;dual=tag=='progressive';cores=[8,10] if tag=='base2' else [10]
        pin(cores);configure_cpu(len(cores));pin(cores)
        base=parent('train');newest.value=-1;reports=[];track=None;point=None;skipped=[]
        if dual:
            flow=CachedFlow(base.history.flow);base.history.flow=flow;tx.send((l,ms));assert ack.recv()=='ready'
        status.send('ready')
        for j in range(12):
            packet=rawpipe.recv_bytes();enter=old.NOW()
            i,center,cut,n_imu,release=old.CAM.unpack_from(packet);assert i==j
            newest.value=i
            payload=memoryview(packet)[old.CAM.size+n_imu:];code=motor.raw12(payload)
            if i==0:
                point=old.select(old.to8(old.mhc(old.unpack(payload,'csi2',128,3968))))
                if point is not None:track=old.Tracker(point,'recover_group')
            rgb=base.process(code,center,l,ms);done=old.NOW()
            ok,xy=track.process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)) if track is not None else (False,np.zeros(2))
            buf[0,i]=rgb;check=zlib.crc32(rgb);rawcrc=zlib.crc32(payload)
            with lock:feature.send((i,0,bool(ok),xy.tolist(),check))
            feature_t=old.NOW()
            reports.append(dict(i=i,slot=0,read=enter,rgb=done,feature=feature_t,ok=bool(ok),xy=xy.tolist(),crc=check,raw_crc=rawcrc))
            if dual:
                codes[i]=code
                if i:flows[i]=flow.last
                tx.send((i,center,enter,release,None if point is None else point.tolist(),rawcrc))
        if dual:
            extra,skipped=ack.recv();reports.extend(extra)
        counter.send(len(reports));extra_info.send(skipped);status.send((None if point is None else point.tolist(),reports))

def main(stage):
    design=json.loads((HERE/'design.json').read_text())
    if stage=='conditional_confirmation':
        gate=json.loads((HERE/'development.json').read_text());assert gate['admitted']
    keys=design[stage];ctx=mp.get_context('spawn');pin([6]);cv2.setNumThreads(1);torch.set_num_threads(1)
    old.HERE=motor.EP if stage=='development' else motor.EP.parent/'tiny-isp'
    with tempfile.TemporaryDirectory() as bundle:
        with tarfile.open(HERE.parents[1]/'camera-residual-cpu.tar.gz') as arc:arc.extractall(bundle,filter='data')
        share=ctx.RawArray(ctypes.c_ubyte,int(np.prod(old.RSH)));buf=np.frombuffer(share,'u1').reshape(old.RSH)
        raw_share=ctx.RawArray(ctypes.c_ushort,12*H*W);flow_share=ctx.RawArray(ctypes.c_float,12*H*W//2);newest=ctx.RawValue('i',-1)
        rawpipe,rawsend=ctx.Pipe(False);pre,fs=ctx.Pipe(False);feat,verified=ctx.Pipe(False);commands,csend=ctx.Pipe(False)
        tickets,send=ctx.Pipe(False);ack,report=ctx.Pipe(False);nr,ns=ctx.Pipe(False);xr,xs=ctx.Pipe(False);lock=ctx.Lock()
        relay_p=ctx.Process(target=relay,args=(pre,verified,share));relay_p.start()
        revise_p=ctx.Process(target=revise,args=(tickets,report,fs,share,raw_share,flow_share,newest,bundle,lock));revise_p.start()
        src=old.make(ctx,publisher,rawsend);worker=old.make(ctx,image,rawpipe,fs,share,raw_share,flow_share,newest,send,ack,ns,xs,bundle,lock);sink_p=old.make(ctx,sink,commands)
        actor=old.actor();tracker=Counted(feat,nr);assert worker[1].recv()=='started'
        order=[(m,s) for m in keys for s in design['starts']];np.random.default_rng(1161021).shuffle(order)
        try:
            for j,(key,start) in enumerate(order):
                for i in range(3):
                    tag=design['modes'][(j+i)%3];p=HERE/stage/key/f'{start}-{tag}.json'
                    if p.is_file():continue
                    rec=old.single((src,worker,sink_p,tracker,csend),actor,buf,key,start,50,20,2,tag)
                    rec['frames']=score(rec,buf);rec['skipped_revisions']=xr.recv()
                    # The normal evaluator labels slot 0 as the own RGB of a non-dual job.
                    # Additional observed own version metrics are kept distinct.
                    with np.load(motor.EP.parent/'confirm/labels'/key/f'{start}.npz') as ar:
                        gt=ar['sharp']
                        for row in rec['frames']:
                            f=row['i'];versions=[a['slot'] for a in rec['logs'] if a['i']==f]
                            for slot in versions:
                                err=np.mean((buf[slot,f].astype('f4')-gt[f])**2)
                                row['own_base_db' if slot==0 else 'own_revision_db']=float(10*np.log10(255**2/max(err,1e-10)))
                    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(p)
                print(stage,j+1,len(order),key,start,flush=True)
        finally:
            for send,_,_ in (src,worker,sink_p):send.send(None)
            for _,_,proc in (src,worker,sink_p):proc.join(6)
            fs.send(None);relay_p.join(6);revise_p.join(6)
if __name__=='__main__':main(sys.argv[1])
