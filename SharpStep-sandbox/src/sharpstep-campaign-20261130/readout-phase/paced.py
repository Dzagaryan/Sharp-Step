"""Measure optical and control timing against one shared mission clock for both camera triggers."""
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
import zlib
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"deadline-optics"))
from devices import CLOCK,RAW,COMMAND,sink,wait
from replay import actor
from vision import worker

def camera(control,data):
    os.sched_setaffinity(0,{28})
    while True:
        job=control.recv()
        if job is None:
            return
        latched=CLOCK()
        path,light,ms=job
        with np.load(path) as a:
            frames=a[f"raw_{light}_{ms}"][-12:]
        control.send("ready")
        centers=control.recv();epoch=CLOCK()+100_000_000;control.send(epoch)
        rows=[]
        for i,c in enumerate(centers):
            t=epoch+c;ready=t+round((.5*ms+14.)*1e6)
            assert latched<t-.5*ms*1e6
            wait(ready);entered=CLOCK()
            data.send_bytes(RAW.pack(i,ms,ready,entered)+frames[i].tobytes())
            rows.append(dict(latch=latched,ready=ready,entered=entered,sent=CLOCK(),sha=hashlib.sha256(frames[i]).hexdigest()))
        control.send(rows)

def psnr(a,ref):
    delta=(a.astype("f4")-ref)**2
    return [float(10*np.log10(255**2/max(v,1e-12))) for v in (delta.mean(),delta[8:-8,8:-8].mean())]

def run_case(ch,model,shared,job):
    import torch
    key,start,light,ms,mode,shift=job
    baseline=BASE/"fast-confirm/images"/key/f"{start}.npz"
    changed=HERE/"images"/key/f"{start}.npz"
    with np.load(changed) as z:
        request=z["request"];chosen=int(shift!=0)
        times=z["centers"] if chosen else request
        common=z["request_sharp"];sharp=z["sharp"] if chosen else common
        point=z["coords"][chosen,0].tolist()
        visible=z["visible"];coord=z["coords"]
        assert bool(z["control_zero_phase_identical"])
    begin=np.floor(request[0]*50)/50-.020
    ticks=begin+np.arange(int(np.ceil((request[-1]-begin+.10)*50))+1)/50
    with np.load(HERE/"actors/test"/(key+".npz")) as z:
        ticks=ticks[ticks<=z["time"][-1]+1e-7];ix=np.searchsorted(z["time"],ticks-1e-6)
        assert np.max(abs(z["time"][ix]-ticks))<1e-5
        obs=z["obs"][ix];recorded=z["actions"][ix]
        offset,order,scale=z["offset"],z["order"],z["scale"]
    pub,vis,sk,res,cmd=ch
    pub.send((str(changed if chosen else baseline),light,ms));vis.send((light,[mode]*12,point));sk.send(len(ticks))
    assert pub.recv()==vis.recv()==sk.recv()=="ready"
    rel=np.rint((times-begin)*1e9).astype("i8").tolist()
    pub.send(rel);epoch=pub.recv()
    last=-1;command=None;angles=None;crc=0;sent=[]
    for i,t in enumerate(ticks):
        nominal=epoch+round((t-begin)*1e9);wait(nominal)
        while res.poll():
            frame,ok,xy,check=res.recv()
            if ok:
                last=frame;command=float(np.clip(-2.4*(xy[0]-191.5)/276.,-.7,.7));crc=check
        x=obs[i].copy()
        if command is not None:
            x[11]=command
        if angles is not None:
            x[36:48]=angles
        with torch.inference_mode():
            angles=model(torch.from_numpy(x)[None])[0].numpy()
        if i==0:
            assert np.max(abs(angles-recorded[i]))<2e-5
        joints=(angles*scale+offset)[order]
        wrote=CLOCK();cmd.send_bytes(COMMAND.pack(i,last,wrote,crc,*joints))
        sent.append(hashlib.sha256(np.asarray(joints,dtype="<f4").tobytes()).hexdigest())
    stamps=pub.recv();analysis=vis.recv();motor=sk.recv()
    while res.poll():
        res.recv()
    for h,m in zip(sent,motor):
        assert h==hashlib.sha256(np.asarray(m[5],dtype="<f4").tobytes()).hexdigest()
    rows=[]
    for i,source in enumerate(stamps):
        assert source["sha"]==analysis[i]["input_sha"] and zlib.crc32(shared[i])==analysis[i]["rgb_crc"]
        t_actual=epoch+rel[i];t_common=epoch+round((request[i]-begin)*1e9)
        hits=[q for q in motor if q[1]==i]
        first=hits[0][3] if hits else None
        row=dict(frame=i,phase=(start+i)%3,first=first,actual=t_actual,request=t_common,
            sharp_actual=psnr(shared[i],sharp[i]),sharp_request=psnr(shared[i],common[i]),track_valid=analysis[i]["valid"],
            latch_margin_ms=(t_actual-ms*.5e6-source["latch"])*1e-6)
        for label,t,ref,geometry in (("actual",t_actual,sharp[i],chosen),("request",t_common,common[i],0)):
            accepted=[q for q in motor if q[3]<=t+1e9/30 and q[1]>=0];k=accepted[-1][1] if accepted else -1
            color=shared[k] if k>=0 else np.zeros_like(common[i])
            row["buf_"+label]=dict(frame=k,db=psnr(color,ref),
                epe=float(np.linalg.norm(analysis[k]["xy"]-coord[geometry,i])/2) if k>=0 and visible[geometry,i] else None,
                visible=bool(visible[geometry,i]))
        rows.append(row)
    return dict(job=job,rows=rows,motor=motor,stamps=stamps,vision=analysis,sent_sha=sent,seed_point=point)

def main():
    import torch
    os.sched_setaffinity(0,{2});torch.set_num_threads(1);cv2.setNumThreads(1)
    model=actor();jobs=[(f"{i:04d}",start,l,ms,m,s) for i in range(2,61,5) for start in (38,98)
        for l in (50,200) for ms in (4,8) for m in ("photon","video") for s in (0,-3)]
    np.random.default_rng(864214).shuffle(jobs)
    ctx=mp.get_context("spawn")
    p,pp=ctx.Pipe();v,vv=ctx.Pipe();s,ss=ctx.Pipe()
    frames,send_frames=ctx.Pipe(False);reports,send_reports=ctx.Pipe(False);commands,send_commands=ctx.Pipe(False)
    with tempfile.NamedTemporaryFile(prefix="sharpstep-camera-phase-") as f:
        f.truncate(12*216*384*3);shared=np.memmap(f.name,shape=(12,216,384,3),dtype="u1",mode="r")
        procs=[ctx.Process(target=camera,args=(pp,send_frames)),ctx.Process(target=sink,args=(ss,commands)),ctx.Process(target=worker,args=(vv,frames,send_reports,f.name))]
        for proc in procs:
            proc.start()
        try:
            assert v.recv()=="ready"
            for job in jobs:
                key,start,l,ms,mode,shift=job
                path=HERE/"test"/key/f"{start}_{l}_{ms}_{mode}_{shift}.json"
                if path.exists():
                    continue
                while not (HERE/"images"/key/f"{start}.npz").is_file() or not (HERE/"actors/test"/(key+".npz")).is_file():
                    time.sleep(.5)
                out=run_case((p,v,s,reports,send_commands),model,shared,job)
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
