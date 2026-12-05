"""Measure the full public TileNoise.acquire after precomputation on actual recreated optical exposures."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from shot_readout import HERE, PreparedTileNoise, TileNoise

RUNS=HERE.parent
SOURCE=RUNS/"north-star-readout-live-dev-v1"
sys.path[:0]=[str(RUNS/"north-star-visual-stop-dev-v1"),str(RUNS.parent/"control_gs"),str(RUNS.parent)]
from optical import LampWorld, FRACTIONS, to_uint8

IDS=(0,36,37,47,54,70)
REPEATS=10


def digest(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def file_hash(p):
    with p.open("rb") as f:
        return sha256(f.read()).hexdigest()


def make_frames():
    frames=[]
    inputs={}
    specs={c["clip_id"]:c for c in json.loads((SOURCE/"design.json").read_text())["clips"]}
    for route, branch in (("edge-confirm-02","right"), ("edge-confirm-04","left")):
        for arm in ("Sm6","Pm6"):
            case=SOURCE/"cases"/f"{route}-{branch}-{arm}-stop"
            for part in ("physics/trajectory.npz","identity.json","vision/camera.json","vision/camera.npz"):
                p=case/part
                inputs[os.path.relpath(p,HERE)]=file_hash(p)
            spec=specs[route]
            cam=json.loads((case/"vision/camera.json").read_text())
            with np.load(case/"physics/trajectory.npz") as z:
                t=z["time_s"]; xyz=z["camera_position_m"][0]; q=z["camera_orientation_wxyz"][0]
            rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
            with np.load(case/"vision/camera.npz") as z:
                truth=z["raw_rgb"][list(IDS)]
            world=LampWorld(spec["scene_seed"],"stop",spec["signal_s"])
            for slot,index in enumerate(IDS):
                row=cam["frames"][index]
                ms=row["exposure_ms"];c=row["center_s"]
                times=c+FRACTIONS*(ms/1000.)
                pos=np.stack([np.interp(times,t,col) for col in xyz.T],axis=1)
                linear,_,_=world.acquire(times,pos,rot(times).as_matrix())
                assert digest(to_uint8(linear))==row["clean_sha"]
                assert digest(truth[slot])==row["raw_sha"]
                frames.append(dict(id=case.name+f"/{index}",route=route,seed=spec["scene_seed"],index=index,
                     ms=ms,rgb=truth[slot],linear=linear,encoded_clean_sha=row["clean_sha"]))
    return frames, inputs


def synthetic_check():
    noise=PreparedTileNoise(67,1000,"serial",shape=(18,80,3),tile_count=6,pin=False)
    traces=[]
    try:
        # Ranges include all internal Poisson branches and readout clipping.
        for i,ms in enumerate((2,8,2,8,2)):
            rng=np.random.default_rng(202465+i)
            if i==0:
                rate=np.resize(np.array([0.,1.e-12,.15,.9,2.,9.999,10.,10.0001,20.,290.,999.99,4100.]),noise.shape)
            elif i==1:
                rate=rng.uniform(0,1100,noise.shape)
            elif i==2:
                rate=np.zeros(noise.shape)
            elif i==3:
                rate=rng.uniform(9.1,9.9,noise.shape)
                noise.draws_per_channel=0  # exercise the deterministic reset path
            else:
                rate=rng.uniform(0,300,noise.shape).astype("f4")
                noise.draws_per_channel=4
            linear=rate/(1000*ms/8.)
            noise.prepare(i,ms)
            counts=np.empty(noise.shape,dtype="i8")
            raw=noise.convert(linear,i,ms,counts)
            ref_c=np.empty_like(counts)
            ref_raw=np.empty_like(raw)
            for tile,(lo,hi) in enumerate(noise.ranges):
                level=1000*ms/8.
                yy=noise.rng(i,tile,ms,1).poisson(level*linear[lo:hi])
                gaussian=noise.rng(i,tile,ms,0).normal(0.,3.,yy.shape)
                ref_c[lo:hi]=yy
                ref_raw[lo:hi]=np.rint(np.clip((yy+gaussian)/level,0.,1.)*255.).astype("u1")
            assert np.array_equal(raw,ref_raw) and np.array_equal(counts,ref_c)
            if i==3:assert noise.records[i]["fallback_tiles"]==6
            traces.append(dict(index=i,ms=ms,channels=counts.size,raw_sha=digest(raw),count_sha=digest(counts),
                               fallback_tiles=noise.records[i]["fallback_tiles"]))
    finally:
        noise.close()
    return traces


def verify_photons(f, adapter):
    i,ms,linear=f["index"],f["ms"],f["linear"]
    adapter.prepare(i,ms)
    counts=np.empty(linear.shape,dtype="i8")
    raw=adapter.convert(linear,i,ms,counts)
    assert np.array_equal(raw,f["rgb"]),f["id"]
    ref=np.empty_like(counts)
    for tile,(lo,hi) in enumerate(adapter.ranges):
        ref[lo:hi]=adapter.rng(i,tile,ms,1).poisson(1000*ms/8.*linear[lo:hi])
    assert np.array_equal(ref,counts),f["id"]
    return dict(id=f["id"],ms=ms,count_sha=digest(ref),raw_sha=digest(raw),
                channels=counts.size,clean_sha=f["encoded_clean_sha"],fallback_tiles=adapter.records[i]["fallback_tiles"])


def qs(x):
    x=np.asarray(x)
    return {k:float(np.percentile(x,q,method="inverted_cdf")) for k,q in (("p50",50),("p95",95),("p99",99))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    os.sched_setaffinity(0,{10})
    frames,inputs=make_frames()
    (out/"inputs.sha256").write_text("".join(f"{v}  {k}\n" for k,v in sorted(inputs.items())))
    tests=synthetic_check()
    # One adapter per method/seed, like a continuing video stream. No result cache.
    instances={ (f["seed"],kind):cls(f["seed"],1000,"parallel") for f in frames[::len(IDS)*2]
                for kind,cls in (("published",TileNoise),("prepared",PreparedTileNoise))}
    verify=[];times=[]
    try:
        for f in frames:
            verify.append(verify_photons(f,instances[f["seed"],"prepared"]))
            for kind in ("published","prepared"):
                n=instances[f["seed"],kind]
                n.prepare(f["index"],f["ms"])
                raw=n.acquire(f["linear"],f["index"],f["ms"])
                assert digest(raw)==digest(f["rgb"])
        rng=np.random.default_rng(10984752)
        starts={f["id"]:int(rng.integers(2)) for f in frames}
        for rep in range(REPEATS):
            for ix in rng.permutation(len(frames)):
                f=frames[ix]
                order=["published","prepared"]
                if (rep+starts[f["id"]])%2:order.reverse()
                for pos,kind in enumerate(order):
                    n=instances[f["seed"],kind]
                    i,ms=f["index"],f["ms"]
                    n.prepare(i,ms)
                    n.pregenerated[i].result()
                    start=time.monotonic_ns()
                    raw=n.acquire(f["linear"],i,ms)
                    elapsed=(time.monotonic_ns()-start)/1e6
                    assert np.array_equal(raw,f["rgb"]),f["id"]
                    r=n.records[i]
                    times.append(dict(id=f["id"],repeat=rep,position=pos,method=kind,acquire_ms=elapsed,
                                      pre_ms=r["read_noise_prepare_ms"],fallback_tiles=r.get("fallback_tiles",0)))
    finally:
        for n in instances.values(): n.close()
    sums={}
    for m in ("published","prepared"):
        rr=[r for r in times if r["method"]==m]
        sums[m]={col:qs([r[col] for r in rr]) for col in ("acquire_ms","pre_ms")}
    diff=[]
    routes=defaultdict(list)
    for i in range(0,len(times),2):
        a,b=sorted(times[i:i+2],key=lambda x:x["method"])
        assert a["method"]=="prepared" and a["id"]==b["id"] and a["repeat"]==b["repeat"]
        d=b["acquire_ms"]-a["acquire_ms"];diff.append(d);routes[a["id"].split("-")[2]].append(d)
    result=dict(frames=len(frames),uses=len(times),photons=sum(v["channels"] for v in verify),checks=verify,
                synthetic_checks=tests,summary=sums,paired_saving_ms=qs(diff),
                positive_pairs=sum(d>0 for d in diff),pairs=len(diff),fallbacks=sum(r["fallback_tiles"] for r in times),
                route_pair_medians_ms={k:median(v) for k,v in routes.items()},
                numpy_version=np.__version__,python=sys.executable,seed=10984752,
                timing_scope="PRE completed before acquire; full public API including futures/transfer/allocation/return")
    (out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (out/"timings.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(times[0]));w.writeheader();w.writerows(times)
    print(json.dumps({k:result[k] for k in ("summary","paired_saving_ms","fallbacks","positive_pairs","pairs","route_pair_medians_ms")},indent=1))


if __name__=="__main__":
    main()
