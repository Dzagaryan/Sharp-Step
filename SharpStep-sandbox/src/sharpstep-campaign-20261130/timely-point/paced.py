"""Crossed image transport and declared-point tracking, with actual motor receipt."""
from pathlib import Path
import cv2
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
import zlib
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
spec=importlib.util.spec_from_file_location("common_actuator_experiment",BASE/"readout-phase/paced.py")
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);common.HERE=HERE
from devices import CLOCK,RAW,COMMAND,sink,wait
from tracker import Tracker
SHAPE=(12,216,384,3)
def camera(ch,pipe,path):
    os.sched_setaffinity(0,{28})
    slots=np.memmap(path,shape=SHAPE,dtype="u1",mode="r+")
    while True:
        job=ch.recv()
        if job is None:
            return
        latched=CLOCK();archive,l,ms,transport=job
        with np.load(archive) as a:
            frames=a[f"raw_{l}_{ms}"][-12:]
        ch.send("ready");centers=ch.recv();epoch=CLOCK()+100_000_000;ch.send(epoch)
        rows=[]
        for i,c in enumerate(centers):
            t=epoch+c;ready=t+round((.5*ms+14.)*1e6)
            assert latched<t-.5*ms*1e6
            wait(ready);entered=CLOCK()
            header=RAW.pack(i,ms,ready,entered)
            if transport=="ring":
                slots[i]=frames[i];pipe.send_bytes(header)
            else:
                pipe.send_bytes(header+frames[i].tobytes())
            sent=CLOCK();rows.append(dict(latch=latched,ready=ready,entered=entered,sent=sent,sha=hashlib.sha256(frames[i]).hexdigest()))
        ch.send(rows)

def vision(ch,pipe,report,out_path,raw_path):
    os.sched_setaffinity(0,{0,2});cv2.setNumThreads(1)
    import torch
    sys.path.insert(0,str(BASE/"fast-restoration"))
    from processor import FastProcessor,photon,History
    torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    raw_bank=np.memmap(raw_path,shape=SHAPE,dtype="u1",mode="r");output=np.memmap(out_path,shape=SHAPE,dtype="u1",mode="r+")
    fast=FastProcessor("video");sample=np.random.default_rng(81452).integers(0,255,size=SHAPE[1:],dtype="u1")
    for i in range(4):
        fast.process(sample,50,8,float(i))
    ch.send("ready")
    while True:
        job=ch.recv()
        if job is None:
            return
        l,modes,point,variant,transport=job;track=Tracker(point,variant)
        fast.h=History();fast.center=None;rows=[]
        ch.send("ready")
        for i,mode in enumerate(modes):
            payload=pipe.recv_bytes();stamp=CLOCK();j,ms,ready,entered=RAW.unpack_from(payload);assert j==i
            if transport=="ring":
                assert len(payload)==RAW.size
                raw=raw_bank[i]
            else:
                assert len(payload)==RAW.size+216*384*3
                raw=np.frombuffer(payload,dtype="u1",offset=RAW.size).reshape(216,384,3)
            rgb=photon.filter_rgb_exact(raw,l,ms) if mode=="photon" else fast.process(raw,l,ms,float(i))
            done=CLOCK()
            ok,xy=track.process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
            output[i]=rgb;crc=zlib.crc32(rgb);report.send((i,bool(ok),xy.tolist(),crc));feature=CLOCK()
            rows.append(dict(i=i,read=stamp,done=done,feature=feature,valid=bool(ok),xy=xy.tolist(),
                input_sha=hashlib.sha256(raw).hexdigest(),rgb_crc=crc))
        ch.send(rows)

class Configured:
    def __init__(self,channel,extra):
        self.channel=channel;self.extra=extra;self.first=True
    def send(self,value):
        if self.first:
            self.channel.send((*value,*self.extra));self.first=False
        else:
            self.channel.send(value)
    def recv(self):
        return self.channel.recv()

def main():
    import torch
    os.sched_setaffinity(0,{4});torch.set_num_threads(1);cv2.setNumThreads(1)
    model=common.actor();design=json.loads((HERE/"selection.json").read_text())
    jobs=[]
    for i in range(3,61,5):
        for start in (38,98):
            for l,ms,mode in ((200,4,"photon"),(50,8,"photon"),(50,8,"video")):
                new=design[f"{l}-{ms}-{mode}"]["tracker"]
                for variant,transport,shift in dict.fromkeys([(v,t,-2) for v in ("single",new) for t in ("pipe","ring")]+[(new,"ring",0)]):
                    jobs.append((f"{i:04d}",start,l,ms,mode,shift,transport,variant))
    np.random.default_rng(415168).shuffle(jobs)
    ctx=mp.get_context("spawn")
    p,pp=ctx.Pipe();v,vv=ctx.Pipe();s,ss=ctx.Pipe()
    frames,send_frames=ctx.Pipe(False);reports,send_reports=ctx.Pipe(False);commands,send_commands=ctx.Pipe(False)
    with tempfile.NamedTemporaryFile(prefix="sharpstep-rgb-") as dst,tempfile.NamedTemporaryFile(prefix="sharpstep-raw-") as src:
        dst.truncate(np.prod(SHAPE));src.truncate(np.prod(SHAPE))
        shared=np.memmap(dst.name,shape=SHAPE,dtype="u1",mode="r")
        procs=[ctx.Process(target=camera,args=(pp,send_frames,src.name)),ctx.Process(target=sink,args=(ss,commands)),
            ctx.Process(target=vision,args=(vv,frames,send_reports,dst.name,src.name))]
        for proc in procs:
            proc.start()
        try:
            assert v.recv()=="ready"
            for job in jobs:
                key,start,l,ms,mode,shift,transport,variant=job
                path=HERE/"test"/key/f"{start}_{l}_{ms}_{mode}_{shift}_{transport}_{variant}.json"
                if path.exists():
                    continue
                capture=HERE/"images"/key/f"{start}.npz"
                while not capture.is_file() or not (HERE/"actors/test"/(key+".npz")).is_file():
                    time.sleep(.5)
                ctrl=(Configured(p,(transport,)),Configured(v,(variant,transport)),s,reports,send_commands)
                out=common.run_case(ctrl,model,shared,job[:6]);out["case"]=job
                with np.load(capture) as z:
                    gt=z["coords"];vis=z["visible"]
                which=int(shift!=0)
                for i,(r,op) in enumerate(zip(out["rows"],out["vision"])):
                    for k,g in (("actual",which),("request",0)):
                        r["observation_error_"+k]=float(np.linalg.norm(op["xy"]-gt[g,i])/2) if op["valid"] and vis[g,i] else None
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(out,allow_nan=False)+"\n");tmp.replace(path)
                print(*job,flush=True)
        finally:
            for channel in (v,p,s):
                channel.send(None)
            for proc in procs:
                proc.join(2)
                if proc.is_alive():
                    proc.terminate();proc.join()
if __name__=="__main__":
    main()
