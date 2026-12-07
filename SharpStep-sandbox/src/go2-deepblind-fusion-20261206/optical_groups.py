"""Prespecified subset based on the effect of delivered motion on visible image structure."""
import argparse
from collections import defaultdict
import csv
import json
import cv2
import numpy as np
from study_data import HERE,Inputs,FLAGS,predictor,motion_maps,write_rows,save_json
from screen import SEEDS
from selection import digest

ROOT=HERE/"optical-groups"
GROUPS=("visible_path","visible_command_delta","visible_command_delta_and_response")
yy,xx=np.mgrid[2:216:4,2:384:4].astype("f4")
points=np.stack((xx,yy,np.ones_like(xx))).reshape(3,-1)
def reblur(frame,mats):
    h=np.linalg.inv(mats)@points
    xy=(h[:,:2]/np.maximum(h[:,2:],.01)).reshape(len(mats),2,*xx.shape)
    accum=np.zeros(xx.shape+(3,),dtype="f4")
    for t,grid in enumerate(xy):
        warped=cv2.remap(frame,grid[0],grid[1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        accum+=warped*(.5 if t in (0,len(xy)-1) else 1.)
    return accum/(len(xy)-1)

def read_rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def build(split):
    cv2.setNumThreads(1)
    if split=="prospective-3":
        from prospective import Stream
        data=Stream(split);command_paths=data.command_paths
    else:
        data=Inputs(split)
        command_paths=[motion_maps(predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["on"]),False) for r in data.routes]
    lookup={(r["route"],int(r["frame"])):r for r in read_rows(HERE/"groups"/(split+".csv")) if int(r["strong"])}
    results=[]
    for i,route in enumerate(data.routes):
        r=route.r
        for j,k in enumerate(r["ids"]):
            if (r["key"],k) not in lookup:continue
            frame=route.x[j].astype("f4");baseline=reblur(frame,data.paths[i][j]);with_command=reblur(frame,command_paths[i][j])
            px=frame[2::4,2::4]
            score=lambda z:float(np.sqrt(np.mean(np.square(z,dtype="f8"))))
            results.append(dict(family=r["family"],route=r["key"],frame=k,visible_path_rms=score(baseline-px),
                                visible_command_delta_rms=score(with_command-baseline),cmd_response=int(lookup[r["key"],k]["cmd_response"])))
    if len(results)!=len(lookup):raise ValueError("Incomplete strong population")
    p=ROOT/"thresholds.json"
    if split=="train":
        record=dict(frames=len(results),families=len({r["family"] for r in results}),quantile=.8,
                    thresholds={k:float(np.quantile([r[k+"_rms"] for r in results],.8)) for k in GROUPS[:2]},
                    training_labels_sha256=digest(HERE/"groups/train.csv"),protocol_sha256=digest(ROOT/"protocol.txt"))
        if p.exists() and json.loads(p.read_text())!=record:raise ValueError("Frozen definition changed")
        save_json(p,record)
    lock=json.loads(p.read_text())
    if lock["protocol_sha256"]!=digest(ROOT/"protocol.txt"):raise ValueError("Source definition changed")
    for r in results:
        for key in GROUPS[:2]:r[key]=int(r[key+"_rms"]>=lock["thresholds"][key])
        r[GROUPS[2]]=int(r[GROUPS[1]] and r["cmd_response"])
    write_rows(ROOT/(split+".csv"),results)
    print(split,{k:sum(r[k] for r in results) for k in GROUPS},flush=True)

def summarize(split):
    if split=="validation":
        finalists=[("spectrum",HERE),("usr",HERE/"round2")]
        tasks=[(arch,arch,list(SEEDS[:1]),lambda a,t,s,root=root:root/"fits"/f"{a}-{t}-{s}"/"validation.csv") for arch,root in finalists]
    else:
        lock=json.loads((HERE/"round3/freeze.json").read_text())
        tasks=[(lock["selected"]["full"],lock["baseline_rgb"],SEEDS,lambda a,t,s:HERE/"round3"/split/f"{a}-{t}-{s}"/"native.csv")]
    pop=read_rows(ROOT/(split+".csv"));out=[]
    for arch,baseline,seeds,file in tasks:
        for k in GROUPS:
            frame=[r for r in pop if int(r[k])];families=sorted({r["family"] for r in frame})
            candidate={(r["route"],r["frame"]):r["family"] for r in frame};v={}
            pairs=[("trajectory",arch,"path",arch,"rgb"),("direct_commands",arch,"path_commands",arch,"path"),
                   ("direct_sensors",arch,"full",arch,"path_commands"),("direct_commands_after_sensors",arch,"full",arch,"path_sensors"),
                   ("all_vs_rgb",arch,"full",baseline,"rgb")]
            for a,t in set((p[1],p[2]) for p in pairs)|set((p[3],p[4]) for p in pairs):
                agg=defaultdict(list)
                for s in seeds:
                    matched=0
                    for row in read_rows(file(a,t,s)):
                        f=candidate.get((row["route"],row["frame"]))
                        if f:
                            if f!=row["family"]:raise ValueError("Family mismatch")
                            agg[f].append(float(row["mse"]));matched+=1
                    if matched!=len(candidate):raise ValueError("Missing or repeated frames")
                v[a,t]=np.array([np.mean(agg[f]) for f in families])
            if families:boot=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
            for key,an,at,bn,bt in pairs:
                x,y=v[an,at],v[bn,bt];lo=hi=point=before=after=""
                if families:
                    before=y.mean();after=x.mean();point=100*(1-after/before)
                    if len(families)>=2:lo,hi=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975])
                out.append(dict(split=split,group=k,arch=an,arm=at,reference_arch=bn,reference_arm=bt,comparison=key,
                           mse_ref=before,mse_new=after,gain=point,low=lo,high=hi,frames=len(frame),routes=len({r["route"] for r in frame}),families=len(families),seeds=len(seeds)))
    write_rows(ROOT/(split+"-gains.csv"),out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=("train","validation","prospective-3"));p.add_argument("--score",action="store_true")
    args=p.parse_args()
    (summarize if args.score else build)(args.split)
