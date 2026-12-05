"""Monocular ray transport to the real camera/control clock with a consumer-side deadline."""
import json
import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from analyze import paired
from landmarks import stereo,choose
from measure import ShortReferences
from prediction import reference
from source import H,calibration,load,write


def payload(data,t,T,uv):
    clock=data["imu_t"]
    begin=np.searchsorted(clock,t,"right")-1
    end=np.searchsorted(clock,T-.0025,"right")
    assert begin>=0 and end>begin and clock[end-1]<=T-.0025
    return (t,T,np.ascontiguousarray(clock[begin:end]),np.ascontiguousarray(data["gyro"][begin:end]),uv)


def transport(query,K,Kinv,axes):
    t,T,clock,omega,uv=query
    grid=np.r_[t,clock[1:],T]
    assert (np.diff(grid)>0).all()
    dR=Rotation.from_rotvec((omega@axes.T)*np.diff(grid)[:,None]).as_matrix()
    rotation=np.eye(3)
    for x in dR: rotation=rotation@x
    warped=np.c_[uv,np.ones(len(uv))]@(K@rotation.T@Kinv).T
    return warped[:,:2]/warped[:,2:]


def get(ride,lane,lanes):
    cv2.setNumThreads(1)
    data,_,_=load(ride);rig=calibration(data,ride)
    short=ShortReferences(rig) if ride=="calibration" else None
    design=json.loads((H/"design.json").read_text())[ride]["windows"]
    dest=H/"pointing"/ride;dest.mkdir(parents=True,exist_ok=True)
    K=rig["K"][0];Ki=np.linalg.inv(K);axes=rig["axes"][0]
    for w in design[lane::lanes]:
        j=w["j"];t=w["t"][2];T=t+.030
        with np.load(H/"frames"/ride/f"{j}-left.npz") as l,np.load(H/"frames"/ride/f"{j}-right.npz") as r:
            now=stereo([l["gray"][2],r["gray"][2]],rig)
            future=[l["gray"][3],r["gray"][3]]
        probes,donors=choose(now)
        uv=now["x"][probes].astype("f8")
        options=dict(now=now,probes=probes,donors=donors,xyz=np.array([now["xyz"][i] for i in probes],"f8").reshape(-1,3))
        answer=transport(payload(data,t,T,uv),K,Ki,axes)
        record=dict(j=j,block=w["block"],uv=uv.tolist())
        if short:
            tick=short.tick(w["t"][3])
            record["actual_tick"]=tick
        ii,obs,geo,_,_=reference(options,future,rig)
        s=json.loads((H/"measurements"/ride/f"{j}.json").read_text())
        assert s["visible"]==len(ii)
        if len(ii)>=5:
            record["error"]=(.4*np.linalg.norm(obs-answer[ii],axis=1)).tolist()
            record["standard"]=s["errors"]["at_target"]["rot"]["direct"]
            record["visual"]=s["errors"]["at_target"]["indiv"]["direct"]
            record["metric"]=s["errors"]["at_target"]["metric_residual"]["direct"]
            record["depth"]=s["depth_m"]
        write(dest/f"{j}.json",record)


def server(pipe,core,K,Ki,axes):
    os.sched_setaffinity(0,{core})
    pipe.send(True)
    while True:
        q=pipe.recv()
        if q is None:return
        pipe.send(transport(q,K,Ki,axes))


def clocked():
    os.sched_setaffinity(0,{24})
    data,_,_=load("calibration");rig=calibration(data,"calibration")
    K=rig["K"][0];Ki=np.linalg.inv(K);axes=rig["axes"][0]
    schedule=json.loads((H/"design.json").read_text())["calibration"]["windows"]
    conn,other=mp.Pipe()
    proc=mp.get_context("fork").Process(target=server,args=(other,25,K,Ki,axes))
    proc.start();assert conn.recv()
    allq=[]
    for w in schedule:
        row=json.loads((H/"pointing/calibration"/f"{w['j']}.json").read_text())
        uv=np.array(row["uv"]).reshape(-1,2)
        q=payload(data,w["t"][2],row["actual_tick"],uv)
        allq.append((q,(q[1]-q[2][-1])*1000,w["j"]))
    for q,_,j in allq[:3]:conn.send(q);conn.recv()
    rows=[]
    for rep in range(3):
        for q,budget,j in allq:
            time.sleep(.010)
            t=time.monotonic_ns()
            conn.send(q)
            max_s=max(0.,budget*.001-(time.monotonic_ns()-t)*1e-9)
            ready=conn.poll(max_s)
            output=conn.recv()
            ms=(time.monotonic_ns()-t)*1e-6
            np.testing.assert_allclose(output,transport(q,K,Ki,axes),atol=1e-10)
            rows.append(dict(rep=rep,j=j,n=len(q[-1]),budget=budget,ms=ms,timely=bool(ready and ms<=budget)))
    conn.send(None);proc.join(5);assert proc.exitcode==0
    write(H/"pointing-clock.json",dict(n=len(rows),on_time=sum(r["timely"] for r in rows),
        time_q=np.quantile([r["ms"] for r in rows],[0,.5,.95,.99,1]).tolist(),
        budget_q=np.quantile([r["budget"] for r in rows],[0,.5,1]).tolist(),rows=rows))


def summary():
    out={}
    for ride in ("calibration","holdout"):
        rows=[json.loads(p.read_text()) for p in sorted((H/"pointing"/ride).glob("*.json"))]
        rows=[r for r in rows if "depth" in r]
        e={k:np.array([np.quantile(r[k],.95) for r in rows]) for k in ("error","standard","visual","metric")}
        res=dict(windows=len(rows),means={k:float(v.mean()) for k,v in e.items()},
                 visual_minus_2d=paired(rows,e["visual"],e["error"]),groups={})
        depth=np.concatenate([r["depth"] for r in rows])
        for lo,hi in ((0,8),(8,20),(20,1000)):
            mask=(depth>=lo)&(depth<hi)
            vals={k:np.concatenate([r[k] for r in rows])[mask] for k in e}
            res["groups"][str(lo)]=dict(n=int(mask.sum()),windows=sum(any(lo<=x<hi for x in r["depth"]) for r in rows),
                p95={k:float(np.quantile(v,.95)) for k,v in vals.items()} if mask.any() else None,
                mean={k:float(v.mean()) for k,v in vals.items()} if mask.any() else None)
        out[ride]=res
    write(H/"pointing-2d.json",out)


if __name__=="__main__":
    if sys.argv[1]=="summary":summary()
    elif sys.argv[1]=="clocked":clocked()
    else:get(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

