"""Apply one frozen full-trajectory decoder to the new material and compare on all common windows."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
FRESH=RUNS/"north-star-fresh-gs20-motion-dev-v1"
TRAINED=RUNS/"north-star-gs20-five-pose-dev-v1"
PRED=RUNS/"north-star-fresh-gs20-predictions-v1"/"predictions"
sys.path.insert(0,str(TRAINED))
from decoder import ORIGINAL, isotropic, get_bands, restore
sys.path.insert(0,str(RUNS/"north-star-continuous-stream-dev-v1"))
from summarize import interval
from build import baseline
from optics import reference_tracks
from evaluate_feature_tracks import follow_tracks
from paired_benchmark import CameraTrack

def read(p):return json.loads(p.read_text())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
def case(name):
    source=read(FRESH/"scores"/(name+".json"));path=FRESH/"images"/name
    arrays={k:np.load(path/(k+".npy"),mmap_mode="r") for k in ("raw20","sharp","depth")}
    with np.load(FRESH/"physical"/name/"physics/trajectory.npz") as z:
        pose=CameraTrack(z["time_s"],z["camera_position_m"][0],z["camera_orientation_wxyz"][0])
    with np.load(PRED/(name+".npz")) as z:
        np.testing.assert_allclose(z["ref_s"],source["center_s"],atol=1.e-12,rtol=0)
        np.testing.assert_allclose(z["ready_s"],np.array(source["center_s"])+.010,atol=1.e-12,rtol=0)
        poses={m:z[m+"_joint"] for m in ("S","C")}
        for array in poses.values():assert not array[~z["history_valid"]].any()
    w=read(TRAINED/"weights.json")["coefficients"]
    photos={k:source["photo"][k] for k in ("raw8","raw20","fast0","fastG")}
    grays={m:[] for m in ("oldS","oldC","fiveS","fiveC")}
    for m in grays:photos[m]=[]
    for i,frame in enumerate(arrays["raw20"]):
        image=frame.astype("f4");spatial=isotropic(image);sharp=arrays["sharp"][i]
        for h in ("S","C"):
            motion=get_bands(image,poses[h][i])
            for label,key,ws in (("old","two-far","old"),("five","five-near","near")):
                m=label+h
                enhanced=restore(image,[*spatial,motion[key]],w[key][ws])
                if label=="old" and i in (0,67,149):np.testing.assert_array_equal(enhanced,ORIGINAL.restore(frame,poses[h][i]))
                grays[m].append(cv2.cvtColor(enhanced,cv2.COLOR_RGB2GRAY))
                err=(enhanced.astype("f4")-sharp)**2
                photos[m].append([float(10*np.log10(255**2/x.mean(dtype="f8"))) if x.any() else None for x in (err,err[8:-8,8:-8])])
    sharp=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in arrays["sharp"]]
    pos,rot=pose(np.array(source["center_s"]));windows=[]
    for original in source["windows"]:
        first=original["start"];sl=slice(first,first+12)
        tr,_,_=reference_tracks(sharp[first],arrays["depth"][sl],pos[sl],rot[sl],max_depth=1.)
        keep=follow_tracks(sharp[sl],tr,2.)[0][-1] if tr.shape[1] else np.zeros(0,bool)
        assert int(keep.sum())==original["support"]
        scores={k:(original["scores"][k] if keep.any() else {"epe_px192":None,"retention":None}) for k in ("raw8","raw20","fast0","fastG")}
        for m,data in grays.items():
            if keep.any():
                held,drift=follow_tracks(data[sl],tr,2.)
                e=np.clip(np.nan_to_num(drift[-1,keep]/2,nan=2.),0.,2.)
                scores[m]=dict(epe_px192=float(e.mean(dtype="f8")),retention=float(held[-1,keep].mean()))
            else:scores[m]=dict(epe_px192=None,retention=None)
        windows.append(dict(first=first,primary=original["primary"],ray=original["ray20"],support=int(keep.sum()),scores=scores))
    assert len(windows)==139
    return dict(route=name,windows=windows,photos=photos)
def aggregate(out):
    rows=[read(p) for p in sorted((out/"scores").glob("*.json"))];assert len(rows)==4
    results={}
    for kind in ("primary","sliding"):
        for level in ("all","high"):
            key=kind+"/"+level;cs={};cover=[]
            for r in rows:
                windows=[w for w in r["windows"] if (kind=="sliding" or w["primary"]) and (level=="all" or w["ray"]>=1.9910740651307515)]
                valid=[w for w in windows if w["support"]];cover.append([len(windows),len(valid),sum(w["support"] for w in valid)])
                ids=list(range(150)) if level=="all" else sorted({i for w in windows for i in range(w["first"],w["first"]+12)})
                cs[r["route"]]={}
                for m,ph in r["photos"].items():
                    vals={f:float(np.mean([w["scores"][m][f] for w in valid])) if valid else None for f in ("epe_px192","retention")}
                    for col,f in enumerate(("full","crop")):
                        a=[ph[i][col] for i in ids if ph[i][col] is not None];vals[f]=float(np.mean(a)) if a else None
                    cs[r["route"]][m]=vals
            controls=["raw8","raw20","fast0","fastG","oldS","fiveS"]
            means={m:{f:interval([v[m][f] for v in cs.values() if v[m][f] is not None]) for f in ("epe_px192","retention","full","crop")} for m in rows[0]["photos"]}
            comparisons={m:{f:interval([(1 if f=="epe_px192" else -1)*(v[m][f]-v["fiveC"][f]) for v in cs.values() if v[m][f] is not None]) for f in ("epe_px192","retention","full","crop")} for m in [*controls,"oldC"]}
            results[key]=dict(states=cs,means=means,cover=np.sum(cover,axis=0).tolist(),comparisons=comparisons,best=min(controls,key=lambda m:means[m]["epe_px192"]["mean"]))
    return results
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE);ap.add_argument("--summary",action="store_true");ap.add_argument("routes",nargs="*")
    a=ap.parse_args();cv2.setNumThreads(1)
    if a.summary:save(a.out/"results.json",aggregate(a.out))
    else:
        for n in a.routes or [f"bridge-{i:02d}" for i in range(1,5)]:
            save(a.out/"scores"/(n+".json"),case(n));print(n,flush=True)
