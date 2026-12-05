"""One continuous physical-camera replay with a single persistent tracking target and motor state."""
from pathlib import Path
import cv2
import hashlib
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
sys.path.insert(0,str(BASE/"deadline-optics"))
from devices import CLOCK,RAW,COMMAND,sink,wait
from replay import actor
sys.path.insert(0,str(BASE/"timely-point"))
from tracker import Tracker
SHAPE=(60,216,384,3)
def camera(ch,report,raw_path):
    os.sched_setaffinity(0,{28});slots=np.memmap(raw_path,shape=SHAPE,dtype="u1",mode="r+")
    while True:
        job=ch.recv()
        if job is None:
            return
        latch=CLOCK();src,i=job;bank=np.load(src,mmap_mode="r")
        frames=np.ascontiguousarray(bank[np.asarray(i),np.arange(len(i))]);ch.send("ready")
        times=ch.recv();epoch=CLOCK()+100_000_000;ch.send(epoch)
        stamps=[]
        for j,c in enumerate(times):
            t=epoch+c;assert latch<t-2_000_000
            ready=t+16_000_000;wait(ready);entered=CLOCK()
            slots[j]=frames[j];report.send_bytes(RAW.pack(j,4,ready,entered));sent=CLOCK()
            stamps.append(dict(ready=ready,entered=entered,sent=sent,latch=latch,sha=hashlib.sha256(frames[j]).hexdigest()))
        ch.send(stamps)
def vision(ch,frames,features,raw_path,output_path):
    os.sched_setaffinity(0,{0,2});cv2.setNumThreads(1)
    sys.path.insert(0,str(BASE/"fast-restoration"))
    from processor import photon
    slots=np.memmap(raw_path,shape=SHAPE,dtype="u1",mode="r")
    images=np.memmap(output_path,shape=SHAPE,dtype="u1",mode="r+")
    ch.send("ready")
    while True:
        point=ch.recv()
        if point is None:
            return
        track=Tracker(point,"recover_group");n=len(slots);rows=[];ch.send("ready")
        for i in range(n):
            msg=frames.recv_bytes();stamp=CLOCK();j,ms,ready,entered=RAW.unpack(msg);assert j==i and ms==4
            raw=slots[i];rgb=photon.filter_rgb_exact(raw,200,ms);done=CLOCK()
            ok,xy=track.process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
            images[i]=rgb;crc=zlib.crc32(rgb);features.send((i,bool(ok),xy.tolist(),crc));feature=CLOCK()
            rows.append(dict(read=stamp,done=done,feature=feature,ok=bool(ok),xy=xy.tolist(),crc=crc,sha=hashlib.sha256(raw).hexdigest()))
        ch.send(rows)
def quality(im,ref):
    diff=(im.astype("f4")-ref)**2
    return [float(10*np.log10(255**2/max(.000001,z))) for z in (diff.mean(),diff[8:-8,8:-8].mean())]
def run(ch,model,image,key,policy,repeat):
    import torch
    root=HERE/"images"/key
    with np.load(root/"labels.npz") as a:
        ids=a["ids"];clock=a["clock"];ticks=a["ticks"];targets=a["coord"];visible=a["visible"]
        tick_xy=a["tick_coord"];tick_visible=a["tick_visible"]
    shifts={"sync":np.zeros(len(ids),int),"fixed":np.ones(len(ids),int),"selective":(ids%3==2).astype(int)}[policy]
    t_obs=clock-.002*shifts;begin=ticks[0]
    with np.load(HERE/"actors/test"/(key+".npz")) as z:
        ix=np.searchsorted(z["time"],ticks-1e-6);assert np.max(abs(z["time"][ix]-ticks))<1e-5
        obs=z["obs"][ix];native=z["actions"][ix];offset,order,scale=z["offset"],z["order"],z["scale"]
    pub,vis,sk,res,cmd=ch
    pub.send((str(root/"raw.npy"),shifts.tolist()));vis.send(targets[shifts[0],0].tolist());sk.send(len(ticks))
    assert pub.recv()==vis.recv()==sk.recv()=="ready"
    relative=np.rint((t_obs-begin)*1e9).astype('i8').tolist();pub.send(relative);epoch=pub.recv()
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
            assert np.max(abs(angles-native[i]))<2e-5
        joints=(angles*scale+offset)[order]
        wrote=CLOCK();cmd.send_bytes(COMMAND.pack(i,last,wrote,crc,*joints))
        sent.append(dict(nominal=nominal,frame=last,crc=crc,yaw=float(x[11]),sha=hashlib.sha256(np.asarray(joints,dtype="<f4").tobytes()).hexdigest()))
    stamps=pub.recv();analysis=vis.recv();motor=sk.recv()
    while res.poll():
        res.recv()
    truth=np.load(root/"sharp.npy",mmap_mode="r")
    rows=[]
    for i,op in enumerate(analysis):
        assert op["sha"]==stamps[i]["sha"] and op["crc"]==zlib.crc32(image[i])
        actual=epoch+relative[i];request=epoch+round((clock[i]-begin)*1e9);hits=[q for q in motor if q[1]==i]
        row=dict(frame=int(ids[i]),phase=int(ids[i]%3),shift_ms=-2*int(shifts[i]),valid=op["ok"],actual=actual,
            request=request,first=(hits[0][3] if hits else None),image_full_db=quality(image[i],truth[shifts[i],i])[0])
        for k,t,g in (("request",request,0),("actual",actual,shifts[i])):
            chosen=[q for q in motor if q[3]<=t+1e9/30 and q[1]>=0];j=chosen[-1][1] if chosen else -1
            color=image[j] if j>=0 else np.zeros((216,384,3),'u1')
            row[k+"_metrics"]=dict(visible=bool(visible[g,i]),own_error=float(np.linalg.norm(op["xy"]-targets[g,i])/2) if op["ok"] and visible[g,i] else None,
                buffer=j,buffer_error=float(np.linalg.norm(analysis[j]["xy"]-targets[g,i])/2) if j>=0 and visible[g,i] else None,db=quality(color,truth[g,i]))
        rows.append(row)
    for h,m in zip(sent,motor):
        assert h["frame"]==m[1] and h["crc"]==m[4] and h["sha"]==hashlib.sha256(np.asarray(m[5],dtype="<f4").tobytes()).hexdigest()
    return dict(key=key,policy=policy,repeat=repeat,rows=rows,motor=motor,stamps=stamps,vision=analysis,sent=sent,
        exposure_intervals_ms=np.round(1000*np.diff(t_obs),6).tolist())
def main():
    import torch
    os.sched_setaffinity(0,{4});torch.set_num_threads(1);cv2.setNumThreads(1)
    model=actor();jobs=[]
    for block in range(4):
        rr=[(f"{i:04d}",k,block) for i in range(4,61,5) for k in ("sync","fixed","selective")]
        np.random.default_rng(74511+block).shuffle(rr);jobs.extend(rr)
    ctx=mp.get_context("spawn")
    p,pp=ctx.Pipe();v,vv=ctx.Pipe();s,ss=ctx.Pipe()
    frames,send_frames=ctx.Pipe(False);reports,send_reports=ctx.Pipe(False);commands,send_commands=ctx.Pipe(False)
    with tempfile.NamedTemporaryFile(prefix="sharpstep-long-rgb-") as dst,tempfile.NamedTemporaryFile(prefix="sharpstep-long-raw-") as src:
        dst.truncate(np.prod(SHAPE));src.truncate(np.prod(SHAPE));image=np.memmap(dst.name,shape=SHAPE,dtype="u1",mode="r")
        procs=[ctx.Process(target=camera,args=(pp,send_frames,src.name)),ctx.Process(target=sink,args=(ss,commands)),
            ctx.Process(target=vision,args=(vv,frames,send_reports,src.name,dst.name))]
        for proc in procs:
            proc.start()
        try:
            assert v.recv()=="ready"
            for key,policy,rep in jobs:
                path=HERE/"test"/key/(policy+f"-{rep}.json")
                if path.exists():
                    continue
                while not (HERE/"images"/key/"complete.json").is_file() or not (HERE/"actors/test"/(key+".npz")).is_file():
                    time.sleep(.5)
                out=run((p,v,s,reports,send_commands),model,image,key,policy,rep)
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(out,allow_nan=False)+"\n");tmp.replace(path)
                print(key,policy,rep,flush=True)
        finally:
            for channel in (v,p,s):
                channel.send(None)
            for proc in procs:
                proc.join(2)
                if proc.is_alive():
                    proc.terminate();proc.join()
if __name__=="__main__":
    main()
