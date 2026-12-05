"""Paired optical comparison on actual S/P sensor poses, recorded photons and motor RGB."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
DATA=RUNS/"north-star-acquisition-confirm-v1"
AUDIT=RUNS/"north-star-acquisition-confirm-audit-v1"
sys.path.insert(0,str(RUNS/"north-star-window-command-live-v1"))
import input_audit as audit
from optical import LampWorld,to_uint8
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints

cv2.setNumThreads(1)
ARM=("Sm6x","Pm6x")
MODES=("raw","Photon","absolute","legacy_png","modern_png")
MEAS=("epe","retention","full_db","crop_db")
def fp(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=1,allow_nan=False)+"\n")
def eq(a,b):
    if a is None or b is None:assert a is b
    else:np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)


def load_route(name,branch,arm,out):
    orig=DATA/"cases"/f"{name}-{branch}-{arm}-stop"
    meta=read(orig/"vision/camera.json")["frames"][36:48]
    centers=np.array([r["center_s"] for r in meta])
    with np.load(orig/"physics/trajectory.npz") as z:
        ts=z["time_s"];native=z["camera_position_m"][0];quat=z["camera_orientation_wxyz"][0]
        xyz=np.column_stack([np.interp(centers,ts,ax) for ax in native.T])
        rot=Slerp(ts,Rotation.from_quat(quat[:,[1,2,3,0]]))(centers).as_matrix()
    with np.load(orig/"vision/centers.npz") as z:
        np.testing.assert_allclose(z["position_m"][36:48],xyz,atol=2e-7,rtol=0)
        np.testing.assert_allclose(z["rotation"][36:48],rot,atol=2e-7,rtol=0)
    with np.load(orig/"vision/camera.npz") as z:
        raw=z["raw_rgb"][36:48].copy()
    with np.load(orig/"vision/motor-rgb.npz") as z:
        fids=z["frame_id"];indices=np.searchsorted(fids,np.arange(36,48))
        assert np.array_equal(fids[indices],np.arange(36,48))
        photon=z["enhanced_rgb"][indices]
    stem=f"{name}-{arm}"
    logged=read(out/"outputs"/(stem+".json"))["frames"]
    with np.load(out/"outputs"/(stem+".npz")) as z:
        methods={k:z[k] for k in ("absolute","legacy_png","modern_png")}
    for j,(r,pred) in enumerate(zip(meta,logged,strict=True)):
        assert fp(raw[j])==r["raw_sha"]==pred["raw_sha"]
        assert fp(photon[j])==r["consumer_rgb_sha256"]==r["enhanced_sha"]
        assert all(fp(images[j])==pred["output_sha"][k] for k,images in methods.items())
    return xyz,rot,centers,dict(raw=raw,Photon=photon,**methods),logged


def targets(xyz,rot,spec):
    world=LampWorld(spec["scene_seed"],"go",spec["signal_s"])
    world.view.atlas=world.atlas["go"]
    sharp=[];depth=[]
    for p,r in zip(xyz,rot,strict=True):
        world.view.paint(p,r)
        sharp.append(to_uint8(world.view.linear));depth.append(world.view.depth.copy())
    return np.stack(sharp),np.stack(depth)


def scored(methods,xyz,rot,sharp,depth):
    sg=grayscale(sharp)
    truth,candidates,_=reference_tracks(sg[0],depth,xyz,rot,max_depth=1.)
    seq={k:grayscale(v) for k,v in methods.items()}
    alive=mask=error=None
    if truth.shape[1]:alive,mask,error=score_track_endpoints(dict(sharp=sg,**seq),truth,2.,2.)
    support=int(mask.sum()) if mask is not None else 0
    values={}
    for k,x in methods.items():
        d=(x.astype("f4")-sharp)**2
        full,crop=[10*np.log10(255**2/m.mean(axis=(1,2,3),dtype=np.float64)) for m in (d,d[:,8:-8,8:-8])]
        values[k]=dict(epe=float(np.mean(error[k])) if support else None,
                       retention=float(alive[k][-1,mask].mean()) if support else None,
                       full_db=float(full.mean()),crop_db=float(crop.mean()),
                       full_frames=full.tolist(),crop_frames=crop.tolist())
    return dict(candidates=candidates,visible=truth.shape[1],eligible=support,
                sharp_sha=fp(sharp),depth_sha=fp(depth),truth_sha=fp(truth),
                eligible_sha=None if mask is None else fp(mask),methods=values)


def interval(vals):
    vals=np.array(vals,float)
    if not len(vals):return dict(n=0,mean=None,ci95=None)
    avg=float(np.mean(vals))
    if len(vals)==1:return dict(n=1,mean=avg,ci95=None)
    h=float(t.ppf(.975,len(vals)-1)*np.std(vals,ddof=1)/np.sqrt(len(vals)))
    return dict(n=len(vals),mean=avg,ci95=[avg-h,avg+h])


def main(out):
    d=read(DATA/"design.json");specs={s["clip_id"]:s for s in d["clips"]}
    results={};frows=[];rrows=[]
    for name,branch in d["assignments"]:
        streams={a:load_route(name,branch,a,out) for a in ARM}
        a=streams["Sm6x"];b=streams["Pm6x"]
        matched=all(np.array_equal(x,y) for x,y in zip(a[:3],b[:3],strict=True))
        matched_raw=sum(np.array_equal(x,y) for x,y in zip(a[3]["raw"],b[3]["raw"],strict=True))
        q={};archive=read(AUDIT/"routes"/(name+".json"))
        if matched:
            sharp,depth=targets(a[0],a[1],specs[name])
            combo={arm+"/"+k:rgb for arm in ARM for k,rgb in streams[arm][3].items()}
            record=scored(combo,a[0],a[1],sharp,depth)
            for arm in ARM:
                q[arm]=dict(record,methods={k:record["methods"][arm+"/"+k] for k in MODES})
        else:
            for arm,(pos,rot,_,rgb,_) in streams.items():
                sharp,depth=targets(pos,rot,specs[name])
                q[arm]=scored(rgb,pos,rot,sharp,depth)
        results[name]=dict(common_geometry=matched,identical_raw_frames=matched_raw,arms=q)
        for arm in ARM:
            truth=archive[arm+"/stop"]["quality"]
            rec=q[arm]
            assert rec["sharp_sha"]==truth["reference_sha"] and rec["eligible"]==truth["eligible"] and rec["candidates"]==truth["detected"]
            for base,arch in (("raw","raw"),("Photon","available")):
                for k in MEAS:eq(rec["methods"][base][k],truth["scores"][arch][k])
            for k,values in rec["methods"].items():
                rrows.append(dict(route=name,arm=arm,method=k,common_geometry=matched,candidates=rec["candidates"],visible=rec["visible"],eligible=rec["eligible"],**{v:values[v] for v in MEAS}))
            for j,row in enumerate(streams[arm][4]):
                sample=dict(route=name,arm=arm,frame=row["frame_id"],exposure_ms=row["exposure_ms"],raw_sha=row["raw_sha"],forward_ms=row["forward_ms"],digital_ms=row["digital_ms"])
                for k in MODES:
                    sample[k+"_full_db"]=rec["methods"][k]["full_frames"][j]
                    sample[k+"_crop_db"]=rec["methods"][k]["crop_frames"][j]
                frows.append(sample)
    ab={}
    for arm in ARM:
        for method in MODES:
            vals=[z["arms"][arm]["methods"][method] for z in results.values()]
            ab[arm+"/"+method]={k:interval([z[k] for z in vals if z[k] is not None]) for k in MEAS}
    prim=[a+"/"+k for a in ARM for k in ("raw","Photon","absolute")]
    strongest=min(["Sm6x/"+k for k in ("raw","Photon","absolute")],key=lambda key:ab[key]["epe"]["mean"])
    cons={}
    for u in [arm+"/"+m for arm in ARM for m in MODES]:
        aa,x=u.split("/")
        for v in [arm+"/"+m for arm in ARM for m in MODES]:
            bb,y=v.split("/")
            effects={k:[] for k in MEAS}
            for row in results.values():
                if aa!=bb and not row["common_geometry"]:continue
                us=row["arms"][aa]["methods"][x];vs=row["arms"][bb]["methods"][y]
                for k in MEAS:
                    if us[k] is not None and vs[k] is not None:effects[k].append((vs[k]-us[k]) if k=="epe" else (us[k]-vs[k]))
            cons[u+" vs "+v]={k:interval(values) for k,values in effects.items()}
    latency={}
    for k in ("forward_ms","digital_ms"):
        values=[r[k] for r in frows]
        latency[k]={label:float(np.quantile(values,p,method="inverted_cdf")) for label,p in (("p50",.50),("p95",.95),("p99",.99))}
    assert len(frows)==288 and len(rrows)==120
    unique_sha=len({r["raw_sha"] for r in frows})
    support={k:sum(z["arms"]["Sm6x"][k] for z in results.values() if z["common_geometry"]) for k in ("candidates","visible","eligible")}
    n=sum(z["common_geometry"] and z["arms"]["Sm6x"]["eligible"]>0 for z in results.values())
    sums=dict(common_geometry_routes=sum(z["common_geometry"] for z in results.values()),supported_common_routes=n,common_tracks=support,
              same_raw_pairs=sum(z["identical_raw_frames"] for z in results.values()),unique_raw_images=unique_sha,
              strongest_S=strongest,absolute=ab,comparisons=cons,latency=latency,route_results=results)
    save(out/"results.json",sums)
    for name,rows in (("frames",frows),("routes",rrows)):
        with (out/(name+".csv")).open("w") as f:
            wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print("Common routes, supported, points:",sums["common_geometry_routes"],n,support["eligible"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=ROOT);main(p.parse_args().out)
