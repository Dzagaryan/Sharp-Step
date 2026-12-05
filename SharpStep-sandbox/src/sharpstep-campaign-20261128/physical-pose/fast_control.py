"""Change only the FAST threshold, including a budget matched to actual feature counts."""
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from data import HERE,STARTS,calibration,load,save
import geometry
from geometry import solve_window,references
from aggregate import err,stats,avg,interval,write_csv
from measure import open_file


class FeaturePair:
    def __init__(self,images,features):
        self.images=list(images);self.features=list(features)

    def detectAndCompute(self,image,mask):
        assert mask is None and image is self.images.pop(0)
        return self.features.pop(0)


def subset(data,cap):
    k,d=data
    if len(k)<=cap:
        return k,d
    ids=sorted(sorted(range(len(k)),key=lambda i:-k[i].response)[:cap])
    return [k[i] for i in ids],d[ids]


def block(ride,b):
    data,blocks,_=load(ride);rig=calibration(data,ride)
    left=open_file(HERE/"frames"/f"{ride}-left-{b}.npz")
    right=open_file(HERE/"frames"/f"{ride}-right-{b}.npz")
    original=geometry.ORB
    assert original.getFastThreshold()==20 and original.getMaxFeatures()==1400
    detectors={20:original,7:cv2.ORB_create(nfeatures=1400,fastThreshold=7)}
    out=[]
    for j,slot in enumerate(STARTS):
        indices=j*12+np.arange(12);ts=left["time_s"][indices]
        seq=[cv2.remap(left["gray"][i],*rig["maps"][0],cv2.INTER_LINEAR) for i in indices]
        side=cv2.remap(right["gray"][j],*rig["maps"][1],cv2.INTER_LINEAR)
        images=(seq[0],side)
        pp={n:[d.detectAndCompute(img,None) for img in images] for n,d in detectors.items()}
        counts={n:[len(k) for k,_ in pair] for n,pair in pp.items()}
        actual=np.minimum(counts[20],counts[7]).tolist();modes={}
        for name,threshold,limit in (("cap20",20,None),("cap7",7,None),("equal20",20,actual),("equal7",7,actual)):
            features=pp[threshold] if limit is None else [subset(p,c) for p,c in zip(pp[threshold],limit)]
            geometry.ORB=FeaturePair(images,features)
            try:
                modes[name]=dict(found=[len(x[0]) for x in features],**solve_window(seq,side,rig))
            finally:
                geometry.ORB=original
        assert modes["equal20"]["found"]==modes["equal7"]["found"]==actual
        out.append(dict(ride=ride,block=b,slot=int(slot),arms=modes,refs=references(data,ts,rig["axes"][0])))
    save(Path("fast-records")/f"{ride}-{b}.json",out)
    print(ride,b,flush=True)


def summarize():
    result={};table=[]
    for ride in ("calibration","holdout"):
        rows=[];matches=0
        for b in range(6):
            xx=json.loads((HERE/"fast-records"/f"{ride}-{b}.json").read_text())
            raw=json.loads((HERE/"records"/f"{ride}-{b}-raw.json").read_text())
            for x,ref in zip(xx,raw):
                assert x["slot"]==ref["slot"] and x["refs"]==ref["references"]
                assert {k:v for k,v in x["arms"]["cap20"].items() if k!="found"}==ref["solution"]
                matches+=1;rows.append(x)
        assert matches==36
        arms={};pairs={}
        for k in rows[0]["arms"]:
            data=[r["arms"][k] for r in rows]
            arms[k]=dict(valid=sum(p["ok"] for p in data),found_left=avg([v["found"][0] for v in data]),
                         found_right=avg([v["found"][1] for v in data]),landmarks=avg([v["initial"] for v in data]),
                         final_tracks=avg([v["tracks"] for v in data]))
        for pair in ("cap","equal"):
            for selection in ("paired","zero_on_fail"):
                selected=[]
                for r in rows:
                    a,b=(r["arms"][pair+k] for k in ("20","7"))
                    mask=a["ok"] and b["ok"]
                    if selection=="paired" and not mask:continue
                    zero=[0.,0.,0.]
                    y=r["refs"]["nominal"];e1=err(a["orientation"] or zero,y);e2=err(b["orientation"] or zero,y)
                    selected.append((r["block"],e1,e2))
                    table.append(dict(ride=ride,block=r["block"],slot=r["slot"],comparison=pair,selection=selection,
                                      valid20=a["ok"],valid7=b["ok"],left20=a["found"][0],right20=a["found"][1],
                                      left7=b["found"][0],right7=b["found"][1],landmarks20=a["initial"],landmarks7=b["initial"],
                                      angle20_deg=e1,angle7_deg=e2,improvement_deg=e1-e2))
                delta=[a-b for _,a,b in selected];means=[avg([a-b for j,a,b in selected if j==i]) for i in range(6)]
                pairs[pair+"_"+selection]=dict(n=len(delta),mean20=avg([a for _,a,_ in selected]),mean7=avg([b for _,_,b in selected]),
                                              delta=stats(delta),block=interval([v for v in means if v is not None]),
                                              wins=sum(d>0 for d in delta),ties=sum(d==0 for d in delta))
        result[ride]=dict(arms=arms,pairs=pairs,matched_raw_replays=matches)
    save("fast-results.json",result);write_csv("fast-windows.csv",table)


if __name__=="__main__":
    cv2.setNumThreads(1)
    if sys.argv[1]=="summary":
        summarize()
    else:
        for r in ("calibration","holdout"):
            for b in range(6):
                if not (HERE/"fast-records"/f"{r}-{b}.json").is_file():
                    block(r,b)
