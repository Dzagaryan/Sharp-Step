"""Paced 30-Hz actual RGB producer, 50-Hz released actor, distinct 12-D receiver."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import zlib
import cv2
import numpy as np
from devices import CLOCK,COMMAND,publisher,sink,wait
from vision import worker

HERE=Path(__file__).resolve().parent
MODES=("photon","rgb","video")
FIXED=[f"{ms}-{m}" for ms in (4,8,12,20) for m in MODES]

def actor():
    import torch
    root=HERE.parents[2]
    src=(root/"runs/go2-gs-corpus-v1/motion/provenance/record_corpus.py").read_text()
    block=src[src.index("    actor = torch.nn.Sequential("):src.index("    robot, imu, contacts")]
    import textwrap
    from types import SimpleNamespace
    vars={"torch":torch,"args":SimpleNamespace(assets=root/"assets/go2-rough")}
    exec(compile(textwrap.dedent(block),"released_native_actor","exec"),vars)
    return vars["actor"]

def click(sharp):
    gray=cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY);mask=np.zeros_like(gray);mask[9:-9,9:-9]=255
    points=cv2.goodFeaturesToTrack(gray,96,.02,6,mask=mask)
    if points is None:
        return [191.5,107.5]
    points=points[:,0]
    return points[np.argmin(np.linalg.norm(points-[191.5,107.5],axis=1))].tolist()

def run_case(ch,job,model,shared):
    import torch
    stage,key,start,l,adc,policy=job
    folder=HERE.parent/("restoration-confirm" if stage=="dev" else "fast-confirm")
    archive=folder/"images"/key/f"{start}.npz"
    with np.load(archive) as z:
        absolute=z["centers"][-12:].copy();sharp=z["sharp"][-12:]
        point=click(sharp[0])
        bank=z["truth"][:,:int(z["n_all"])]
        idx=np.linalg.norm(bank[0]-point,axis=1).argmin() if bank.shape[1] else None
        truth=bank[:,idx] if idx is not None and np.linalg.norm(bank[0,idx]-point)<.2 else None
    begin=int(np.floor(absolute[0]*50))/50-.020
    times=np.rint((absolute-begin)*1e9).astype("i8").tolist()
    tick_sim=begin+np.arange(int(np.ceil((absolute[-1]-begin+.10)*50))+1)/50
    with np.load(HERE/"actors"/stage/(key+".npz")) as z:
        # A reproducible native reset can leave fewer optional drain ticks after a complete optical window.
        tick_sim=tick_sim[tick_sim<=z["time"][-1]+1e-7]
        ix=np.searchsorted(z["time"],tick_sim-1e-6)
        assert np.max(abs(z["time"][ix]-tick_sim))<1e-5
        obs=z["obs"][ix];recorded=z["actions"][ix]
        offset,order,scale=z["offset"],z["order"],z["scale"]
    if policy.startswith("phase"):
        manifest=json.loads((HERE/"schedule.json").read_text())
        opts=manifest[str(l)][str(adc)][policy]["by_phase"]
        ops=[opts[str((start+i)%3)] for i in range(12)]
    else:
        ops=[policy]*12
    ms=[int(o.split("-")[0]) for o in ops];modes=[o.split("-")[1] for o in ops]
    pub,vis,sk,res,cmd=ch
    pub.send((str(archive),l,begin));vis.send((l,modes,point));sk.send(len(tick_sim))
    assert pub.recv()==vis.recv()==sk.recv()=="ready"
    epoch=CLOCK()+40_000_000
    pub.send((epoch,times,ms,adc))
    last=-1;angles=None;yaw=None;checksum=0;sent=[]
    for j,t in enumerate(tick_sim):
        nominal=epoch+round((t-begin)*1e9);wait(nominal)
        while res.poll():
            i,ok,xy,crc=res.recv()
            if ok:
                last=i;yaw=float(np.clip(-2.4*(xy[0]-191.5)/276.,-.7,.7));checksum=crc
        x=obs[j].copy()
        if yaw is not None:
            x[11]=yaw
        if angles is not None:
            x[36:48]=angles
        with torch.inference_mode():
            angles=model(torch.from_numpy(x)[None])[0].numpy()
        if j==0:
            assert np.max(abs(angles-recorded[j]))<2e-5
        joint=(angles*scale+offset)[order]
        wrote=CLOCK()
        cmd.send_bytes(COMMAND.pack(j,last,wrote,checksum,*joint))
        sent.append([j,nominal,last,checksum,hashlib.sha256(np.asarray(joint,dtype="<f4").tobytes()).hexdigest()])
    camera=pub.recv();vision=vis.recv();motor=sk.recv()
    while res.poll():
        res.recv()
    out=[]
    for i in range(12):
        assert camera[i]["crc"]==vision[i]["input_sha"] and zlib.crc32(shared[i])==vision[i]["rgb_crc"]
        stamp=epoch+times[i];hits=[r for r in motor if r[1]==i]
        at=[r for r in motor if r[3]<=stamp+1e9/30 and r[1]>=0]
        chosen=at[-1][1] if at else -1
        stats=[]
        for k in (i,chosen):
            if k<0:
                stats.append(None);continue
            delta=(shared[k].astype("f4")-sharp[i])**2
            mse=[float(delta.mean()),float(delta[8:-8,8:-8].mean())]
            stats.append([float(10*np.log10(255**2/max(a,1e-12))) for a in mse])
        err=None if chosen<0 or truth is None else float(np.linalg.norm(vision[chosen]["xy"]-truth[i])/2)
        out.append(dict(frame=i,phase=(start+i)%3,ms=ms[i],mode=modes[i],center=stamp,first=hits[0][3] if hits else None,
            selected=chosen,psnr=stats[0],delivered=stats[1],epe=err,ready_ns=camera[i]["ready"],
            close_latch_margin_ms=(stamp-ms[i]*.5e6-camera[i]["latch"])*1e-6))
    for s,r in zip(sent,motor):
        assert s[0]==r[0] and s[2]==r[1] and s[3]==r[4] and s[4]==hashlib.sha256(np.array(r[5],dtype="<f4").tobytes()).hexdigest()
    return dict(job=job,frames=out,actor=sent,motor=motor,publisher=camera,vision=vision,
        point=point,gt_available=truth is not None)

def main(stage,smoke,all_fixed=False):
    import torch
    os.sched_setaffinity(0,{2});torch.set_num_threads(1);cv2.setNumThreads(1)
    model=actor()
    if stage=="dev":
        ids=range(1,5);arms=FIXED
    else:
        ids=range(1,61,5);arms=None
    jobs=[]
    for i in ids:
        for start in (38,98):
            source=HERE.parent/("restoration-confirm" if stage=="dev" else "fast-confirm")
            windows=json.loads((source/"images"/f"{i:04d}"/"complete.json").read_text())["windows"]
            if start not in windows:
                continue
            for l in (50,200):
                for adc in (2,14):
                    opts=arms
                    if opts is None:
                        selection=json.loads((HERE/"schedule.json").read_text())[str(l)][str(adc)]
                        opts=list(dict.fromkeys(["phase","phase_photon",selection["best_fixed"],selection["best_photon"],"20-video","4-photon"]))
                        if all_fixed:
                            opts=list(dict.fromkeys(opts+FIXED))
                    jobs.extend((stage,f"{i:04d}",start,l,adc,p) for p in opts)
    np.random.default_rng(54920).shuffle(jobs)
    if smoke:
        jobs=[("dev","0001",38,50,14,"20-video"),("dev","0001",38,50,2,"4-photon")]
    ctx=mp.get_context("spawn")
    p,pp=ctx.Pipe();v,vv=ctx.Pipe();s,ss=ctx.Pipe()
    frames,send_frames=ctx.Pipe(False);reports,send_reports=ctx.Pipe(False);commands,send_commands=ctx.Pipe(False)
    with tempfile.NamedTemporaryFile(prefix="sharpstep-deadline-rgb-") as f:
        f.truncate(12*216*384*3)
        shared=np.memmap(f.name,shape=(12,216,384,3),dtype="u1",mode="r")
        procs=[ctx.Process(target=publisher,args=(pp,send_frames)),ctx.Process(target=sink,args=(ss,commands)),
               ctx.Process(target=worker,args=(vv,frames,send_reports,f.name))]
        for proc in procs:
            proc.start()
        try:
            assert v.recv()=="ready"
            for job in jobs:
                stage,key,start,l,adc,policy=job
                path=HERE/("smoke" if smoke else stage)/key/f"{start}_{l}_{adc}_{policy}.json"
                if path.exists():
                    continue
                result=run_case((p,v,s,reports,send_commands),job,model,shared)
                path.parent.mkdir(exist_ok=True,parents=True)
                temp=path.with_suffix(".tmp");temp.write_text(json.dumps(result,allow_nan=False)+"\n");temp.replace(path)
                print(*job,flush=True)
        finally:
            for channel in (v,p,s):
                channel.send(None)
            for proc in procs:
                proc.join(2)
                if proc.is_alive():
                    proc.terminate();proc.join()

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("dev","test"));parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--all-fixed",action="store_true")
    args=parser.parse_args();main(args.stage,args.smoke,args.all_fixed)
