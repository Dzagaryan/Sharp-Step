"""Test a temporal descriptor fallback on raw GrandTour images after a geometric failure."""
import json
import sys
import tarfile
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from correct_axes import CheckedReference
from sensors import CACHE,HERE,MISSIONS,SPEC
from visual import orientation,solve


def raw_frame(archive,i):
    data=np.frombuffer(archive.extractfile(f"hdr_front/{i:06d}.jpeg").read(),"u1")
    rgb=cv2.imdecode(data,cv2.IMREAD_COLOR)
    return cv2.cvtColor(cv2.resize(rgb,(480,320),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)


def descriptor(first,last,k,d):
    orb=cv2.ORB_create(nfeatures=1400,fastThreshold=20)
    roi=np.zeros(first.shape,"u1")
    roi[80:240]=255
    a,da=orb.detectAndCompute(first,roi)
    b,db=orb.detectAndCompute(last,roi)
    matches=[] if da is None or db is None else cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True).match(da,db)
    kept=[m for m in matches if m.distance<=60]
    uv=np.array([a[m.queryIdx].pt for m in kept],"f4").reshape(-1,2)
    vv=np.array([b[m.trainIdx].pt for m in kept],"f4").reshape(-1,2)
    return dict(matches=len(kept),**orientation(uv,vv,k,d))


def worker(tag):
    cv2.setNumThreads(1)
    ref=CheckedReference(tag)
    old={}
    if tag in MISSIONS:
        old={r["start"]:r for r in json.loads((HERE/"corrected"/(tag+".json")).read_text())}
    starts=sorted(old) if old else range(110,700,20)
    dest=HERE/"mono"
    dest.mkdir(exist_ok=True)
    rows=[]
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as arc:
        for i in starts:
            ids=np.arange(i,i+4)
            phys=ref.window(ids)
            if not phys["eligible"]:
                rows.append(dict(i=i,valid_reference=False));continue
            old_images=None
            if old:
                normal=old[i]["arms"]["raw"]
            else:
                old_images=[raw_frame(arc,j) for j in ids]
                normal=solve(old_images,ref.k,ref.d)
            extra=None
            elapsed=0.
            if normal["pose"] is None:
                first,last=(old_images[0],old_images[-1]) if old_images is not None else (raw_frame(arc,ids[0]),raw_frame(arc,ids[-1]))
                before=time.perf_counter()
                extra=descriptor(first,last,ref.k,ref.d)
                elapsed=time.perf_counter()-before
            base=Rotation.identity() if normal["pose"] is None else Rotation.from_rotvec(normal["pose"])
            chosen=Rotation.from_rotvec(extra["pose"]) if extra and extra["pose"] is not None else base
            truth=Rotation.from_rotvec(phys["pose"])
            e0=float(np.rad2deg((base.inv()*truth).magnitude()))
            if old:
                np.testing.assert_allclose(e0,old[i]["arms"]["raw"]["error_deg"],atol=1e-9)
            e1=float(np.rad2deg((chosen.inv()*truth).magnitude()))
            wrong=float(np.rad2deg((chosen*truth).magnitude()))
            if normal["pose"] is not None:
                assert e0==e1
            rows.append(dict(i=i,valid_reference=True,original_valid=normal["pose"] is not None,extra=extra,
                             angle=phys["angle_deg"],raw=e0,rescue=e1,inverse=wrong,ms=1000*elapsed))
    (dest/(tag+".json")).write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")


def summarize():
    groups={}
    for subset,tags in (("previous",MISSIONS),("transfer",SPEC["train"])):
        missions={}
        records=[]
        for tag in tags:
            data=json.loads((HERE/"mono"/(tag+".json")).read_text())
            rows=[r for r in data if r["valid_reference"]]
            if subset=="transfer":
                earlier={r["i"]+j for r in json.loads((HERE/("axis-"+tag+".json")).read_text())["windows"] for j in range(4)}
                assert not any(r["i"]+j in earlier for r in rows for j in range(4))
            extra=[r for r in rows if r["extra"] is not None and r["extra"]["pose"] is not None]
            records.extend(rows)
            missions[tag]=dict(n=len(rows),calls=sum(not r["original_valid"] for r in rows),rescues=len(extra),
                               raw=float(np.mean([r["raw"] for r in rows])),
                               two=float(np.mean([r["rescue"] for r in rows])),added=[r["i"] for r in extra])
        adds=[r for r in records if r["extra"] and r["extra"]["pose"] is not None]
        cost=[r["ms"] for r in records if r["extra"] is not None]
        delta=np.array([r["raw"]-r["two"] for r in missions.values()])
        ix=np.random.default_rng(391172).integers(len(delta),size=(20000,len(delta)))
        groups[subset]=dict(n=len(records),calls=len(cost),added=len(adds),
                         plus=sum(r["rescue"]<r["raw"] for r in adds),worse=sum(r["rescue"]>r["raw"] for r in adds),
                         correct_sign=sum(r["angle"]>=1 and r["rescue"]<r["inverse"] for r in adds),
                         evaluated_sign=sum(r["angle"]>=1 for r in adds),
                         mean_raw=float(np.mean([r["raw"] for r in missions.values()])),mean_two=float(np.mean([r["two"] for r in missions.values()])),
                         gain=float(delta.mean()),ci=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),
                         time_p50_p95_ms=np.quantile(cost,[.5,.95]).tolist() if cost else None,
                         extra_angles=[r["angle"] for r in adds],extra_errors=[r["rescue"] for r in adds],missions=missions)
    (HERE/"mono-results.json").write_text(json.dumps(groups,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    summarize() if sys.argv[1]=="summary" else worker(sys.argv[1])

