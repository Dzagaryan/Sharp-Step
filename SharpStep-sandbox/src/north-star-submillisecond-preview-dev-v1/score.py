"""Compare true 4-kHz trajectories and a 200-Hz representation of the very same movements."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/"north-star-common-landmark-optics-dev-v1/independent"))
from noise_observer import render, kernel, TileNoise, hash_rgb, wilson
from measure import BRANCHES
CENTER=48.5/30
DESIGN=json.loads((HERE/"design.json").read_text())


def load(path):
    with np.load(path) as z:
        return dict(z)


def interpolator(z, stride):
    t=z["time_s"][::stride]
    p=z["camera_position_m"][0,::stride]
    rot=Rotation.from_quat(z["camera_orientation_wxyz"][0,::stride][:,[1,2,3,0]])
    interpolate=Slerp(t,rot)
    def sample(u):
        return np.stack([np.interp(u,t,col) for col in p.T],axis=-1),interpolate(u).as_matrix()
    return sample


def integrate(view, func, ms, n):
    times,_=render.quadrature(np.array([CENTER]),ms,n)
    pos,rot=func(times[0])
    # The signed native integrator has a fixed per-sample weight of 1/48.
    chunks=[kernel(view,pos[i:i+48],rot[i:i+48]) for i in range(0,n,48)]
    return sum(chunks)/len(chunks)


def likelihood(mean,ms):
    center=mean.mean(axis=0)
    dose=1000*ms/8
    var=center/dose+9/dose**2+(1/255)**2/12
    delta=mean-center
    slopes=(2*delta/var).reshape(3,-1)
    offsets=(delta*delta/var).sum(axis=(1,2,3))
    def decide(raw):
        return int(np.argmax(slopes@(raw/255.-center).ravel()-offsets))
    return decide


def classify(means, family_index,ms):
    headers=[("dense48","dense48"),("coarse48","coarse48"),("coarse48","dense48"),("dense48","dense192")]
    confusion={a+"_observes_"+b:np.zeros((3,3),int) for a,b in headers}
    heads={name:likelihood(means[name],ms) for name in ("dense48","coarse48")}
    camera=TileNoise(62481317,1000,"serial",pin=False)
    try:
        for b in ("dense48","coarse48","dense192"):
            for branch in range(3):
                for repeat in range(48):
                    index=10000000+family_index*100000+ms*1000+branch*48+repeat
                    camera.prepare(index,ms)
                    raw=camera.acquire(means[b][branch],index,ms)
                    for a,target in headers:
                        if target==b:
                            confusion[a+"_observes_"+b][branch,heads[a](raw)]+=1
    finally:
        camera.close()
    return {k:dict(correct=int(m.trace()),total=int(m.sum()),confusion=m.tolist(),wilson_per_branch=[wilson(m[i,i],48) for i in range(3)]) for k,m in confusion.items()}


def first(a,b,t):
    diff=(a!=b).reshape(len(t),-1).any(axis=1)
    return float(t[np.flatnonzero(diff)[0]]) if diff.any() else None


def score(job):
    family,index=job
    paths=[HERE/"physical"/f"{family}-{b}" for b in BRANCHES]
    assert all((p/"finished.txt").is_file() for p in paths)
    records=[load(p/"physics/trajectory.npz") for p in paths]
    native=[load(p/"native.npz") for p in paths]
    clocks={}
    for p,z,e in zip(paths,records,native,strict=True):
        np.testing.assert_allclose(z["time_s"],np.arange(6721)/4000,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(np.diff(e["step"]),1)
        np.testing.assert_allclose(np.diff(e["imu_s"]),.00025,rtol=0,atol=.000001)
        np.testing.assert_allclose(e["motor_s"],np.arange(84)/50,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(e["t"],z["time_s"])
        np.testing.assert_array_equal(e["joint"],z["joint_target_issued_rad"][0,1:])
        events=json.loads((p/"wire.json").read_text())
        assert len({k["hex"] for k in events})==1
        timeline={k["kind"]:k["sim_s"] for k in events}
        np.testing.assert_allclose([timeline[k] for k in ("issued","motor","observer")],[1.56,1.56,1.565],atol=1e-12,rtol=0)
        clocks[p.name]=timeline
    differences={}
    for i,j in itertools.combinations(range(3),2):
        z,y=records[i],records[j]
        t=z["time_s"]
        result={k:first(z[k][0],y[k][0],t) for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n")}
        for k in ("cmd","joint","actor"):
            result[k]=first(native[i][k],native[j][k],native[i]["motor_s"])
            assert abs(result[k]-1.620)<1e-12
        assert all(x is None or x>=1.620-1e-10 for x in result.values())
        differences[f"{BRANCHES[i]}:{BRANCHES[j]}"]=result
    fine=[interpolator(z,1) for z in records]
    coarse=[interpolator(z,20) for z in records]
    p0,r0=fine[0](np.array([.5/30]))
    seed=next(s["scene_seed"] for s in DESIGN["clips"] if s["family"]==family)
    view=render.Renderer.from_pose(p0[0],r0[0],seed,True)
    exposures={}
    for ms in (2,8,20):
        means={key:np.stack([integrate(view,func,ms,n) for func in fs]) for key,fs,n in (
            ("dense48",fine,48),("dense192",fine,192),("coarse48",coarse,48))}
        if ms==2:
            for vals in means.values():
                np.testing.assert_array_equal(vals[0],vals[1])
                np.testing.assert_array_equal(vals[0],vals[2])
        image_keys={k:[hash_rgb(c) for c in v] for k,v in means.items()}
        separation={k:float(255*np.sqrt(np.mean(np.ptp(v,axis=0)**2))) for k,v in means.items()}
        coarse_error=[float(255*np.sqrt(np.mean((a-b)**2))) for a,b in zip(means["dense48"],means["coarse48"],strict=True)]
        quad_error=[float(255*np.sqrt(np.mean((a-b)**2))) for a,b in zip(means["dense48"],means["dense192"],strict=True)]
        exposures[ms]=dict(classification=classify(means,index,ms),clean_hashes=image_keys,
                           class_range_RMS_rgb8=separation,coarse_minus_dense_RMS_rgb8=coarse_error,
                           dense48_minus_dense192_RMS_rgb8=quad_error)
    return family,dict(native=clocks,first_difference_s=differences,exposures=exposures)


def main(out,workers):
    for filename in ("native.npz","physics/trajectory.npz"):
        a=load(HERE/"physical/turn-01-keep"/filename)
        b=load(HERE/"repeat/turn-01-keep"/filename)
        assert a.keys()==b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
    families=sorted({s["family"] for s in DESIGN["clips"]})
    with ProcessPoolExecutor(workers) as ex:
        result=dict(ex.map(score,[(f,i) for i,f in enumerate(families)]))
    totals={}
    for ms in (2,8,20):
        rows=[v["exposures"][ms]["classification"] for v in result.values()]
        totals[ms]={k:dict(correct=sum(v[k]["correct"] for v in rows),total=sum(v[k]["total"] for v in rows)) for k in rows[0]}
    out.write_text(json.dumps(dict(repeat="turn-01-keep",families=result,totals=totals),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=HERE/"results.json")
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args(); main(a.output,a.workers)
