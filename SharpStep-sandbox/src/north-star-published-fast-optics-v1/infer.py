"""Official DeepBlind HDF5, causal single RGB. CPU FP32, one complete call per assignment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
DATA=RUNS/"north-star-acquisition-confirm-v1"
PUB=RUNS/"go2-gs-confirmation-v1/frozen/runs/go2-published-baselines.uqFOEQkd"
sys.path[:0]=[str(PUB),str(RUNS.parent)]
from published import DeepGyro

FP=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,d):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=1,allow_nan=False)+"\n");tmp.replace(p)


def network_input(rgb):
    return torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None].div_(255).contiguous(memory_format=torch.channels_last)


def absolute(x):
    return np.rint(255*np.clip(x,0,1)).astype("u1")


def png(x,legacy):
    shifted=x+max(-np.min(x),0) if legacy else x-np.min(x)
    peak=float(shifted.max())
    if peak:
        shifted/=peak
    return np.clip(shifted*255,0,255).astype("u1")


def main(out):
    assert len(os.sched_getaffinity(0))==1
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    weights=PUB/"DeepBlind.hdf5"
    with weights.open("rb") as f:weight_sha=hashlib.file_digest(f,"sha256").hexdigest()
    expected=read(RUNS/"go2-published-baselines.uqFOEQkd/comparisons.json")["provenance"]["weights_sha256"]["DeepBlind.hdf5"]
    assert weight_sha==expected
    model=DeepGyro(weights).to("cpu",memory_format=torch.channels_last).eval()
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        warm=torch.full((1,3,216,384),.5).contiguous(memory_format=torch.channels_last)
        model(warm)
        design=read(DATA/"design.json")
        assert len(design["assignments"])==12
        save(out/"implementation.json",dict(weights=weight_sha,torch=torch.__version__,threads=torch.get_num_threads(),
             interop_threads=torch.get_num_interop_threads(),affinity=sorted(os.sched_getaffinity(0)),
             device="CPU",model="Intel Core i9-14900KF",frame_shape=[216,384,3],source=str(PUB.relative_to(RUNS))))
        for q,(name,branch) in enumerate(design["assignments"]):
            for arm in (("Sm6x","Pm6x") if q%2==0 else ("Pm6x","Sm6x")):
                case=DATA/"cases"/f"{name}-{branch}-{arm}-stop"/"vision"
                rows=read(case/"camera.json")["frames"][36:48]
                with np.load(case/"camera.npz") as z:
                    raw=z["raw_rgb"][36:48].copy()
                record=[];images={k:[] for k in ("absolute","legacy_png","modern_png")}
                for i,(r,rgb) in enumerate(zip(rows,raw,strict=True),36):
                    assert r["frame_id"]==i and FP(rgb)==r["raw_sha"]
                    t0=time.perf_counter_ns()
                    inp=network_input(rgb)
                    t1=time.perf_counter_ns()
                    prediction=model(inp)
                    t2=time.perf_counter_ns()
                    x=prediction[0].permute(1,2,0).contiguous().numpy()
                    radiometric=absolute(x)
                    t3=time.perf_counter_ns()
                    assert x.shape==rgb.shape and np.isfinite(x).all()
                    values={"absolute":radiometric,"modern_png":png(x,False),"legacy_png":png(x,True)}
                    for key,val in values.items():images[key].append(val)
                    record.append(dict(frame_id=i,exposure_ms=r["exposure_ms"],raw_sha=r["raw_sha"],network_sha=FP(x),
                                       output_sha={k:FP(v) for k,v in values.items()},range=[float(x.min()),float(x.max())],
                                       forward_ms=(t2-t1)*1e-6,digital_ms=(t3-t0)*1e-6))
                stem=f"{name}-{arm}"
                np.savez(out/(stem+".npz"),**{k:np.stack(v) for k,v in images.items()})
                save(out/(stem+".json"),dict(route=name,arm=arm,frames=record))
                print(stem,len(rows),round(np.median([r["forward_ms"] for r in record]),1),"ms median",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",default=ROOT/"outputs",type=Path)
    main(a.parse_args().out)
