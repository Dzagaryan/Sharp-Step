"""Replay encoded JPEG bytes on the capture clock and score actual deadline reception."""
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tarfile
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import fast
from sensors import CACHE, HERE as PARENT, MISSIONS, SPEC, read

HERE=Path(__file__).resolve().parent
CLOCK=time.monotonic_ns
DEADLINE=1e9/30


def vision(connection,core,k,d):
    os.sched_setaffinity(0,{core})
    cv2.setNumThreads(1)
    gc.disable()
    op=fast.Descriptors(300)
    connection.send("ready")
    while True:
        mode=connection.recv()
        if mode=="close":
            break
        first=fast.decode(np.frombuffer(connection.recv_bytes(),"u1"))
        p=fast.corners(first,300)
        old=p.copy()
        prior=fast.direct_prior(first) if mode=="direct" else op.prepare(first)
        prev=first
        for j in range(3):
            current=fast.decode(np.frombuffer(connection.recv_bytes(),"u1"))
            p,old=fast.track(prev,current,p,old)
            prev=current
        base=fast.endpoint(p,old,k,d)
        if base is not None:
            connection.send((base,False))
        else:
            e=fast.direct(prior,current,k,d) if mode=="direct" else op.solve(prior,current,k,d)
            connection.send((e,True))


def submit(conn,mode,frames,periods):
    conn.send(mode)
    zero=CLOCK()
    for i,buf in enumerate(frames):
        when=zero+int(periods[i]*1e9)
        remaining=(when-CLOCK())/1e9
        if remaining>0:
            time.sleep(remaining)
        sent=CLOCK()
        conn.send_bytes(buf)
    remaining=max(0.,(sent+DEADLINE-CLOCK())/1e9)
    signalled=conn.poll(remaining)
    if signalled:
        pose,called=conn.recv()
        seen=CLOCK()
        expired=seen-sent>DEADLINE
    else:
        seen=CLOCK()
        # Drain late information separately; the consumer has already committed identity.
        pose,called=conn.recv()
        seen=CLOCK()
        expired=True
    return dict(pose=pose,called=called,expired=bool(expired),ms=(seen-sent)/1e6)


def run(tag,cores):
    os.sched_setaffinity(0,{cores[0]})
    ca,camera=read(CACHE/tag,"hdr_front",["timestamp"])
    info=ca["camera_info"]
    k=np.array(info["K"]).reshape(3,3)
    k[:2]/=4
    k[:2,2]-=.375
    d=np.array(info["D"])
    c,remote=mp.Pipe()
    worker=mp.get_context("fork").Process(target=vision,args=(remote,cores[1],k,d))
    worker.start();assert c.recv()=="ready"
    source=json.loads((HERE/"confirm"/(tag+".json")).read_text())
    chosen=[r for r in source if r["eligible"] and (r["start"]%100==5 or r["pose"]["base"] is None)]
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as archive:
        def data(i):
            return [archive.extractfile(f"hdr_front/{j:06d}.jpeg").read() for j in range(i,i+4)]
        def clocks(i):
            ts=camera["timestamp"][i:i+4]
            return ts-ts[0]
        warm=data(100)
        for a in ("direct","orb300"):
            submit(c,a,warm,clocks(100))
        rows=[]
        for j,row in enumerate(chosen):
            i=row["start"]; buf=data(i); dt=clocks(i)
            out={}
            for mode in (("direct","orb300") if j%2==0 else ("orb300","direct")):
                res=submit(c,mode,buf,dt)
                actual=res["pose"]
                expected=row["pose"][mode]
                assert (actual is None)==(expected is None)
                if actual is not None:
                    np.testing.assert_allclose(actual,expected,atol=1e-9)
                truth=Rotation.from_rotvec(row["ref"])
                est=Rotation.identity() if (res["expired"] or actual is None) else Rotation.from_rotvec(actual)
                res["error_deg"]=float(np.degrees((est.inv()*truth).magnitude()))
                res["on_time_pose"]=bool(not res["expired"] and actual is not None)
                out[mode]=res
            rows.append(dict(i=i,angle=row["angle"],failed=row["pose"]["base"] is None,arms=out))
    c.send("close");worker.join(5)
    assert worker.exitcode==0
    dest=HERE/"paced"
    dest.mkdir(exist_ok=True)
    (dest/(tag+".json")).write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")


def summarize():
    groups={}
    for label,tags in (("different_missions",SPEC["train"]),("same_missions_new_windows",MISSIONS)):
        ms={tag:json.loads((HERE/"paced"/(tag+".json")).read_text()) for tag in tags}
        rows=[r for v in ms.values() for r in v]
        stat={}
        for arm in ("direct","orb300"):
            r=[a["arms"][arm] for a in rows]
            stat[arm]=dict(timely_message=sum(not x["expired"] for x in r),
                           timely_pose=sum(x["on_time_pose"] for x in r),
                           late_return=sum(x["expired"] for x in r),
                           timely_rescue=sum(x["called"] and x["on_time_pose"] for x in r),
                           mean_error=float(np.mean([np.mean([e["arms"][arm]["error_deg"] for e in v]) for v in ms.values()])),
                           p50_p95_max_ms=np.quantile([x["ms"] for x in r],[.5,.95,1]).tolist())
        groups[label]=dict(n=len(rows),no_primary=sum(x["failed"] for x in rows),arms=stat)
    (HERE/"paced-results.json").write_text(json.dumps(groups,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="summary":
        summarize()
    else:
        run(sys.argv[1],list(map(int,sys.argv[2:])))

