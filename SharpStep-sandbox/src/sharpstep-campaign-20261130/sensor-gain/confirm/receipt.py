"""Monotonic two-process gain command delivery against frozen simulated physical photosites."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import struct
import sys
import threading
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sensor import PROFILES,record
BASE=HERE.parents[1]
sys.path.insert(0,str(BASE/"embedded-camera"))
from native import next_gain
from mosaic import SITES


def controller(rx,tx,profiles,allowed):
    os.sched_setaffinity(0,{25})
    tx.send(("ready",))
    while True:
        packet=rx.recv_bytes()
        if not packet:
            break
        j,iso,ready=struct.unpack_from("<iiq",packet)
        raw=np.frombuffer(packet,dtype="<u2",offset=16).reshape(216,384)
        received=time.monotonic_ns()
        mode=next_gain(profiles,raw,iso,2000,allowed)
        tx.send((j+1,mode,ready,received,time.monotonic_ns()))
    tx.send(None)


def wait_until(stamp):
    wait=(stamp-time.monotonic_ns())/1e9
    if wait>0:
        time.sleep(wait)


def playback(codes,profiles,allowed,read_ms):
    rx,send=mp.Pipe(duplex=False)
    read,tx=mp.Pipe(duplex=False)
    proc=mp.Process(target=controller,args=(rx,tx,profiles,allowed))
    proc.start()
    rx.close()
    tx.close()
    assert read.recv()==("ready",)
    messages={}
    def receive():
        while True:
            result=read.recv()
            if result is None:
                break
            j,mode,ready,received,decision=result
            messages[j]=dict(mode=mode,ready=ready,controller_received=received,computed=decision,camera_received=time.monotonic_ns())
    reader=threading.Thread(target=receive)
    reader.start()
    # Readout completes after 12ms exposure from its first photon.
    period=round(1e9/30)
    readout=round((12+read_ms)*1e6)
    origin=time.monotonic_ns()+8_000_000
    chosen=2000
    applied=[]
    try:
        for i,variants in enumerate(codes):
            lock=origin+i*period
            wait_until(lock)
            msg=messages.get(i,{})
            accepted=i>0 and msg.get("camera_received",lock+1)<=lock
            if accepted:
                chosen=msg["mode"]
            ready=lock+readout
            wait_until(ready)
            publish=time.monotonic_ns()
            send.send_bytes(struct.pack("<iiq",i,chosen,ready)+variants[chosen].tobytes())
            applied.append(dict(lock=lock,ready=ready,publish=publish,mode=chosen,accepted=accepted))
        send.send_bytes(b"")
        reader.join(timeout=5)
        if reader.is_alive():
            raise RuntimeError("Command receiver did not drain")
        assert len(messages)==len(codes)
        for i,row in enumerate(applied):
            m=messages[i+1]
            row.update(proposed_next=m["mode"],receipt_ms=(m["camera_received"]-row["ready"])/1e6,
                       compute_ms=(m["computed"]-m["controller_received"])/1e6,
                       actual_margin_ms=((origin+(i+1)*period)-m["camera_received"])/1e6)
    finally:
        send.close()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        read.close()
    assert proc.exitcode==0
    return applied


def scene_codes(path,mi):
    # Reproduce the registered generator without exposing any future-mode candidates to the selector.
    from run import light_schedule
    rng=np.random.default_rng([181906,mi,int(path.stem),0])
    doses=light_schedule(rng,False)
    with np.load(path) as a:
        clean=a["sharp"]
    mosaic=np.empty(clean.shape[:3],dtype="u1")
    for y,x,c in SITES:
        mosaic[:,y::2,x::2]=clean[:,y::2,x::2,c]
    codes=[]
    for i,dose in enumerate(doses):
        e=rng.poisson((mosaic[i].astype("f4")/255)*dose)
        p=rng.normal(size=e.shape)
        row=rng.normal(size=(len(e),1))
        codes.append({iso:record(e,p,row,iso) for iso in PROFILES})
    return clean,codes,doses


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--read-ms",required=True,type=int,choices=(8,16))
    args=parser.parse_args()
    os.sched_setaffinity(0,{24,26})
    from run import RawCamera, Stream, score
    import cv2,torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p=BASE/"cfa-camera-transfer"
    profiles={int(k):v["measured"] for k,v in json.loads((HERE.parent/"calibrations.json").read_bytes()).items()}
    des=json.loads((p/"design.json").read_bytes())
    missions=sorted(des["folds"]["train"]|des["folds"]["holdout"])
    models={"train":RawCamera().model,"holdout":torch.jit.load(str(p/"anchored-student/parents/holdout.pt")).eval()}
    for mi,m in enumerate(missions):
        fold="holdout" if m in des["folds"]["train"] else "train"
        filepaths=sorted((p/"anchored-student/fresh/raw"/m).glob("*.npz"))
        for index,path in enumerate(filepaths[:3] if args.read_ms==16 else filepaths):
            dest=HERE/"receipts"/str(args.read_ms)/m/f"{path.stem}.json"
            if dest.exists():
                continue
            clean,imgs,doses=scene_codes(path,mi)
            saved=json.loads((HERE/"scores"/m/f"{path.stem}.json").read_bytes())["jumps"]
            result={}
            arms=[("two",[800,2000]),("headroom",list(PROFILES))]
            if (index+mi)%2:
                arms.reverse()
            for name,allowed in arms:
                recv=playback(imgs,profiles,allowed,args.read_ms)
                obj=Stream(models[fold])
                for i,(r,dose) in enumerate(zip(recv,doses)):
                    iso=r["mode"]
                    pair,clip=obj.process(imgs[i][iso],iso,profiles[iso],dose,12)
                    proposed=obj.choose("read_opt",{k:profiles[k] for k in allowed},i+1)
                    assert r["proposed_next"]==proposed
                    r.update(compact_mse=score(pair[1],clean[i])[0],clip=clip,offline_mode=saved[name][i]["iso"])
                    if all(z["offline_mode"]==z["mode"] for z in recv[:i+1]):
                        np.testing.assert_allclose(r["compact_mse"],saved[name][i]["compact"][0],atol=1e-6,rtol=0)
                result[name]=recv
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
            tmp.replace(dest)
            print(args.read_ms,m,path.stem,flush=True)


if __name__=="__main__":
    main()
