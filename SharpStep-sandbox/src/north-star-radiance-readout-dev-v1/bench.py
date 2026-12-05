"""Replay causal pose groups and compare native full-frame and strip accumulators."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from radiance import StripIntegrator

HERE = Path(__file__).resolve().parent
RUNS=HERE.parent
BASE=RUNS/"north-star-early-phase-live-v1"
sys.path[:0]=[str(RUNS/"north-star-visual-stop-live-v1"),str(RUNS.parent/"control_gs")]
from live_optics import LiveLamp
from optical import FRACTIONS,LampWorld,to_uint8
from tile_noise import TileNoise
from concurrent_camera import AsynchronousServo,pinned_pool


def sha(a): return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(p): return json.loads(p.read_text())
def save(path, obj): path.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")


def inputs():
    dd=read(BASE/"design.json")
    for spec in dd["clips"]:
        for arm in ("S0","Pm6"):
            case,=(BASE/"cases").glob(f"{spec['clip_id']}-*-{arm}-stop")
            rows=read(case/"vision/camera.json")["frames"]
            ids=(0,35,36,46,54,55,56,70)
            with np.load(case/"vision/camera.npz") as z:
                raw=z["raw_rgb"][list(ids)]
            with np.load(case/"physics/trajectory.npz") as z:
                t=z["time_s"]
                xyz=z["camera_position_m"][0]
                q=z["camera_orientation_wxyz"][0]
            rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
            for idx,frame in enumerate(ids):
                r=rows[frame]
                ms=r["exposure_ms"]
                local_t=r["center_s"]+FRACTIONS*(ms/1000.)
                tick=np.searchsorted(t,local_t-1e-10)
                pos=np.stack([np.interp(local_t,t,col) for col in xyz.T],axis=1)
                rr=rot(local_t).as_matrix()
                groups=[]
                for k in np.unique(tick):
                    use=k==tick
                    groups.append((t[k],local_t[use],pos[use],rr[use]))
                assert len(local_t)==24 and all(max(ts)<=observed+1e-10 for observed,ts,_,_ in groups)
                assert groups[-1][0]<=r["complete_native_s"]+1e-10
                yield dict(tag=f"{case.name}-f{frame}",groups=groups,ms=ms,frame=frame,seed=spec["scene_seed"],
                           event=spec["signal_s"],row=r,raw=raw[idx],case=case.name)


def add_standard(pool,finisher,lamp,summed,ts,pos,rot):
    jobs=[pool.submit(lamp.paint_one,float(t),p,r) for t,p,r in zip(ts,pos,rot,strict=True)]
    return finisher.submit(AsynchronousServo.add_group,summed,jobs)


def plus_one(data, mode, paced, lamp, strip, pool, finisher):
    start=time.monotonic_ns()
    summed=np.zeros((216,384,3),dtype="f8")
    handles=[]
    g0=data["groups"][0][0]
    submit_errors=[]
    for stamp,ts,pos,rot in data["groups"]:
        due=start+int((stamp-g0)*1e9) if paced else start
        if paced:
            remaining=due-time.monotonic_ns()
            if remaining>0:time.sleep(remaining*1e-9)
        group_start=time.monotonic_ns()
        if paced:submit_errors.append((group_start-due)*1e-6)
        if mode=="published":future=add_standard(pool,finisher,lamp,summed,ts,pos,rot)
        else:future=strip.submit(summed,ts,pos,rot)
        handles.append(future)
    for handle in handles:handle.result()
    end=time.monotonic_ns()
    return summed, dict(total_ms=(end-start)*1e-6,last_group_ms=(end-group_start)*1e-6,
                        max_release_error_ms=max(submit_errors,default=0.))


def main():
    os.environ["SHARPSTEP_RENDER_CPUS"]="0,2,4,6,12,14"
    os.environ["SHARPSTEP_FINISH_CPU"]="10"
    os.sched_setaffinity(0,{8})
    pool=pinned_pool(6,"SHARPSTEP_RENDER_CPUS")
    finisher=pinned_pool(1,"SHARPSTEP_FINISH_CPU")
    rng=random.Random(173903)
    metadata={}
    rows=[]
    instances={}
    try:
        for data in inputs():
            seed,event,frame,case=[data[k] for k in ("seed","event","frame","case")]
            if (seed,event) not in instances:
                lamp=LiveLamp(seed,"stop",event)
                strip=StripIntegrator(lamp,pool)
                reference=LampWorld(seed,"stop",event)
                noise=TileNoise(seed,1000,"serial",pin=False)
                instances[(seed,event)]=(lamp,strip,reference,noise)
            lamp,strip,ref,noise=instances[(seed,event)]
            expected=np.zeros(ref.view.linear.shape,dtype="f8")
            acc=np.zeros_like(expected)
            group_hashes=[]
            count_stop=0
            for stamp,ts,pos,rot in data["groups"]:
                for t,p,r in zip(ts,pos,rot,strict=True):
                    stop=t>=event
                    count_stop+=int(stop)
                    ref.view.atlas=ref.atlas["stop" if stop else "go"]
                    ref.view.paint(p,r)
                    expected+=ref.view.linear
                strip.submit(acc,ts,pos,rot).result()
                np.testing.assert_array_equal(acc,expected)
                group_hashes.append(sha(acc))
            clean=expected/24
            assert sha(to_uint8(clean))==data["row"]["clean_sha"]
            noise.prepare(frame,data["ms"])
            raw=noise.acquire(clean,frame,data["ms"])
            np.testing.assert_array_equal(raw,data["raw"])
            assert sha(raw)==data["row"]["raw_sha"]
            metadata[data["tag"]]=dict(case=case,frame=frame,ms=data["ms"],stop_samples=count_stop,
                groups=[len(x[1]) for x in data["groups"]],clean_sha=sha(to_uint8(clean)),sum64_sha=sha(expected),
                raw_sha=sha(raw),cumulative_group_sha=group_hashes)
            for pace in (False,True):
                for rep in range(6):
                    modes=["published","strip"]
                    rng.shuffle(modes)
                    for mode in modes:
                        total,timing=plus_one(data,mode,pace,lamp,strip,pool,finisher)
                        assert sha(total)==metadata[data["tag"]]["sum64_sha"]
                        rows.append(dict(case=data["tag"],mode=mode,pace="native" if pace else "burst",
                                         repeat=rep,**timing))
    finally:
        pool.shutdown()
        finisher.shutdown()
        for lamp,strip,ref,noise in instances.values():noise.close()
    assert len(metadata)==32 and len(rows)==768 and any(0<v["stop_samples"]<24 for v in metadata.values())
    with (HERE/"timings.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(HERE/"equivalence.json",metadata)
    summary={}
    for pace in ("burst","native"):
        def quantiles(values):
            x=sorted(values)
            return dict(p50=x[math.ceil(.5*len(x))-1],p95=x[math.ceil(.95*len(x))-1],minimum=x[0],maximum=x[-1])
        summary[pace]={}
        for metric in ("total_ms","last_group_ms","max_release_error_ms"):
            arrays={}
            for mode in ("published","strip"):
                samples=[r for r in rows if r["pace"]==pace and r["mode"]==mode]
                assert len(samples)==192
                arrays[mode]=[r[metric] for r in samples]
            summary[pace][metric]={m:quantiles(v) for m,v in arrays.items()}
            summary[pace][metric]["paired_gain"]=quantiles([a-b for a,b in zip(arrays["published"],arrays["strip"],strict=True)])
    save(HERE/"results.json",dict(cases=len(metadata),trials=len(rows),criteria=dict(
        all_bit_exact=True,engineering_comparison=any(summary[p]["total_ms"]["paired_gain"]["p50"]>0 for p in summary)),
        metrics=summary))
    print(json.dumps(summary,indent=1))


if __name__=="__main__":main()
