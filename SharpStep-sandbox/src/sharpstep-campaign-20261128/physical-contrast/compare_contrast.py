"""Compare detector threshold and local photometry on identical OctoSense stereo pairs."""
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
CAM=HERE.parent
sys.path[:0]=[str(CAM/"physical-bridge"),str(HERE.parents[2])]
from video import load
from octosense_replay import rectify
cv2.setNumThreads(1)
CLAHE={name:cv2.createCLAHE(clipLimit=lim,tileGridSize=(8,8)) for name,lim in (("clahe15",1.5),("clahe3",3.))}
NAMES=("raw","clahe15","unsharp","clahe3")
THRESHOLDS=(20,12,7)


def transform(img,name):
    if name=="raw":
        return img
    if name=="unsharp":
        return cv2.addWeighted(img,1.6,cv2.GaussianBlur(img,(0,0),1.),-.6,0)
    return CLAHE[name].apply(img)


def scores(left,right,orb,matcher,direction):
    a,da=orb.detectAndCompute(left,None)
    b,db=orb.detectAndCompute(right,None)
    if da is None or db is None:
        return dict(matches=0,background=0.,corrected=0.,cells=0)
    matched=matcher.match(da,db)
    src=np.asarray([a[v.queryIdx].pt for v in matched]).reshape(-1,2)
    dst=np.asarray([b[v.trainIdx].pt for v in matched]).reshape(-1,2)
    dx,dy=(src-dst).T
    valid=(np.array([v.distance for v in matched])<=60)&(dx*direction>0)&(dx*direction<=160)
    inliers=valid&(abs(dy)<=1.5)
    bg=.5*sum(int((valid&(abs(dy-v)<=1.5)).sum()) for v in (-16.,16.))
    h,w=left.shape
    cells=np.floor(src[inliers]/[w/6,h/4]).astype(int)
    count=int(inliers.sum())
    return dict(matches=count,background=bg,corrected=count-bg,cells=len(np.unique(cells,axis=0)))


def key(name,threshold):
    return name+"-"+str(threshold)


def evaluate(ride,block,arms):
    data,_,_=load(ride)
    _,maps,direction=rectify(data)
    observations=CAM/"physical-restoration/observations"
    images=[]
    for side in ("left","right"):
        with np.load(observations/f"{ride}-{side}-{block}.npz") as z:
            images.append(z["gray"])
    with (CAM/"physical-restoration/scores"/f"{ride}-{block}.csv").open() as f:
        archive=list(csv.DictReader(f))
    orbs={th:cv2.ORB_create(nfeatures=300,fastThreshold=th) for th in THRESHOLDS}
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    records=[]
    for j,(left,right) in enumerate(zip(*images,strict=True)):
        tab={}
        for name in NAMES:
            required=[th for th in THRESHOLDS if (name,th) in arms]
            if not required:
                continue
            clock=time.perf_counter_ns()
            rect=[cv2.remap(transform(im,name),*mp,cv2.INTER_LINEAR) for im,mp in zip((left,right),maps)]
            prep=(time.perf_counter_ns()-clock)/1e6
            for th in required:
                at=time.perf_counter_ns()
                item=scores(*rect,orbs[th],matcher,direction)
                item.update(preparation_ms=prep,service_ms=prep+(time.perf_counter_ns()-at)/1e6)
                tab[key(name,th)]=item
        assert tab["raw-20"]["matches"]==int(archive[j]["unprocessed"])
        records.append(tab)
    assert len(records)==48
    d=HERE/"records"
    d.mkdir(exist_ok=True)
    (d/f"{ride}-{block}.json").write_text(json.dumps(records)+"\n")
    return records


def train():
    arms=[(n,th) for n in NAMES for th in THRESHOLDS]
    records=[v for b in range(4) for v in evaluate("calibration",b,arms)]
    means={key(*arm):np.mean([r[key(*arm)]["corrected"] for r in records]) for arm in arms}
    def order(arm):
        n,th=arm
        return means[key(*arm)],n=="raw",th,-NAMES.index(n)
    candidates=dict(threshold=[a for a in arms if a[0]=="raw"],photometric=[a for a in arms if a[1]==20],full=arms)
    selection={k:max(v,key=order) for k,v in candidates.items()}
    (HERE/"frozen.json").write_text(json.dumps(dict(means=means,selection=selection),indent=2)+"\n")


def paired(delta):
    x=np.asarray(delta)
    h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=x.mean(),ci95=[x.mean()-h,x.mean()+h],positive_blocks=int((x>0).sum()))


def test():
    sel=json.loads((HERE/"frozen.json").read_text())["selection"]
    sel["default"]=["raw",20]
    arms={tuple(a) for a in sel.values()}
    out={}
    for ride,blocks in (("calibration",(4,5)),("holdout",range(6))):
        sets=[evaluate(ride,b,arms) for b in blocks]
        absolute={}
        for k,arm in sel.items():
            obs=[r[key(*arm)] for group in sets for r in group]
            absolute[k]={m:np.mean([s[m] for s in obs]) for m in ("matches","background","corrected","cells")}
            absolute[k].update(p10_matches=np.quantile([s["matches"] for s in obs],.1),
                               p95_service_ms=np.quantile([s["service_ms"] for s in obs],.95))
        comps={}
        for a,b in (("full","threshold"),("full","default"),("threshold","default"),("photometric","default")):
            comps[a+"-"+b]={}
            for m in ("matches","background","corrected","cells"):
                delta=[np.mean([r[key(*sel[a])][m]-r[key(*sel[b])][m] for r in block]) for block in sets]
                comps[a+"-"+b][m]=paired(delta)
        out[ride]=dict(absolute=absolute,comparisons=comps)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="train":
        train()
    elif sys.argv[1]=="test":
        test()
    else:
        raise ValueError(sys.argv[1])
