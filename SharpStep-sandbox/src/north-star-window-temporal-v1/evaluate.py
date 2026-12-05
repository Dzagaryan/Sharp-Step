"""Run complete pixels through every shutter/postprocess combination, score both windows on common support."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

from temporal import ROOT, Temporal, RGBAlignment, DiagnosticAlignment, cv2, np
from temporal_photon_gs import Fusion
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints
from photon_restore import filter_rgb

RUNS=ROOT.parent
POLICY=RUNS/"north-star-window-policy-v1"
IMAGES=RUNS/"north-star-window-optics-v1"/"cases"
NATIVE=RUNS/"north-star-preview-confirm-v1"/"cases"
PRES=("S","C_active","F2","F8")
POSTS=("raw","photon","temporal","oracle")
BASELINES=tuple(f"{s}_{p}" for s in ("S","F2","F8") for p in ("raw","photon","temporal"))+("GS8_motion_photon",)
CANDIDATE="C_active_temporal"
METRICS=("epe","retention","full","crop")

def read(path):
    return json.loads(path.read_text())

def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

def schedule(name):
    ids=read(POLICY/"schedules"/(name+".json"))["rows"]
    assert [r["frame_id"] for r in ids]==list(range(30,48))
    return {pre:[r["choices"][pre]["ms"] for r in ids] for pre in PRES}

def bank(name):
    with np.load(IMAGES/(name+".npz")) as z:
        return {k:z[k] for k in ("raw2","raw8","photon2","photon8","sharp","depth","position","rotation")}

def produce(d,ms,compat):
    causal=Temporal(RGBAlignment())
    oracle=Temporal(DiagnosticAlignment(d["depth"],d["position"],d["rotation"]))
    if compat:
        assert len(set(ms))==1
        legacy=[Fusion("rgb_flow",ms[0]),Fusion("oracle2",ms[0],truth=oracle.alignment.truth)]
    stacks={p:[] for p in POSTS}
    for j,m in enumerate(ms):
        raw=d["raw"+str(m)][j]
        photon=d["photon"+str(m)][j]
        np.testing.assert_array_equal(filter_rgb(raw,1000,m),photon)
        temporal=causal.restore(raw,m)[0]
        upper=oracle.restore(raw,m)[0]
        if compat:
            np.testing.assert_array_equal(temporal,legacy[0](raw,j))
            np.testing.assert_array_equal(upper,legacy[1](raw,j))
        if j==0:
            np.testing.assert_array_equal(temporal,photon)
            np.testing.assert_array_equal(upper,photon)
        for key,array in zip(POSTS,(raw,photon,temporal,upper),strict=True):
            stacks[key].append(array)
    return {k:np.stack(v) for k,v in stacks.items()}

def score(d,outputs,start,old):
    s=slice(start-30,start-30+12)
    sharp=d["sharp"][s]
    gray={"sharp":grayscale(sharp)}
    truth,detected,_=reference_tracks(gray["sharp"][0],d["depth"][s],d["position"][s],d["rotation"][s],max_depth=1.)
    sigs={}
    for k,full in outputs.items():
        stack=full[s]
        sig=sha(stack)
        sigs[k]=sig
        if sig not in gray:gray[sig]=grayscale(stack)
    eligible=0
    if truth.shape[1]:
        alive,mask,errs=score_track_endpoints(gray,truth,2.,2.)
        eligible=int(mask.sum())
    assert eligible==old["eligible"]
    arms={}
    cache={}
    for k,sig in sigs.items():
        if sig not in cache:
            diff=outputs[k][s].astype(np.float32)-sharp
            def db(x):
                return float(np.mean(10*np.log10(255**2/np.mean(x*x,axis=(1,2,3),dtype=np.float64))))
            cache[sig]=dict(epe=float(np.mean(errs[sig])) if eligible else None,
                retention=float(alive[sig][-1,mask].mean()) if eligible else None,
                retained=int(alive[sig][-1,mask].sum()) if eligible else 0,
                full=db(diff),crop=db(diff[:,8:-8,8:-8]),rgb_sha256=sig)
        arms[k]=cache[sig]
        if k in old["arms"]:
            for metric in METRICS:
                old_value=old["arms"][k][metric]
                if old_value is None:assert arms[k][metric] is None
                else:assert abs(old_value-arms[k][metric])<1e-7,(k,start,metric)
    return dict(detected=int(detected),geometric=truth.shape[1],eligible=eligible,arms=arms)

def work(job):
    idx,name=job
    os.sched_setaffinity(0,{24+idx%3})
    cv2.setNumThreads(1)
    sched=schedule(name)
    data=bank(name)
    with np.load(NATIVE/name/"vision/photon-rgb.npz") as f:
        source=f["enhanced_rgb"][30:48]
    outputs={"GS8_motion_photon":source}
    computed={}
    old=read(POLICY/"scores"/(name+".json"))["windows"]
    for pre in ("F2","F8","S","C_active"):
        pattern=tuple(sched[pre])
        if pattern not in computed:
            computed[pattern]=produce(data,pattern,compat=name.endswith("positive") and pre in ("F2","F8"))
        for post in POSTS:outputs[pre+"_"+post]=computed[pattern][post]
    windows={str(start):score(data,outputs,start,old[str(start)]) for start in (36,30)}
    # The same actual history and shutters must yield identical post-pixels until the first differing shutter.
    n=next((j for j,(a,b) in enumerate(zip(sched["S"],sched["C_active"])) if a!=b),18)
    for post in POSTS:np.testing.assert_array_equal(outputs["S_"+post][:n],outputs["C_active_"+post][:n])
    digest={k:sha(v) for k,v in outputs.items()}
    result=dict(case=name,windows=windows,selected=sched,common_prefix_frames=n,output_sha=digest,
             legacy_equal_frame_pairs=72 if name.endswith("positive") else 0)
    save(ROOT/"scores"/(name+".json"),result)
    print(name,flush=True)

def main():
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
    names=[p.stem for p in sorted(IMAGES.glob("*.npz"))]
    assert len(names)==36
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(work,enumerate(names)))

if __name__=="__main__":
    main()
