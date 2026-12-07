"""Audit whether the close-surface failure mode also occurs in the original and independent cohorts."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
import numpy as np
from study_data import HERE,write_rows,save_json
from data import read
from convergence_validation import compare,PAIRS
from extended_data import GeometryInputs
from prospective import FrameArray
from selection import digest
import clearance

ROOT=HERE/"near-surface/cohorts"
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def historical(split):
    d=GeometryInputs(split)
    results=[]
    for i,j in d.hard:
        r=d.routes[i].r;depth=d.depth[i][j]
        valid=depth[np.isfinite(depth)&(depth>0)]
        results.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],median_m=float(np.median(valid))))
    return results

def render(job):
    cohort,spec,selected=job
    root=HERE/cohort;key=spec["key"];d=root/"dataset"/key
    _,_,p,rot,v=clearance.imaging.geometry(root,dict(clip_id=key,scene_seed=spec["scene"]))
    rec=read(d/"complete.json");v.bounds[2]-=rec["floor_lowered_m"]
    for k in rec["moved_props"]:
        box=v.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    v.call=clearance.imaging.fast_sharp()
    with np.load(root/"coldstart"/(key+".npz")) as f:
        y=FrameArray(f["y"],np.load(d/"sharp.npy",mmap_mode="r"))
    out=[]
    for j in selected:
        v.paint(p[j],rot[j])
        np.testing.assert_array_equal(clearance.imaging.render.to_uint8(v.linear),y[j])
        dep=v.depth[::2,::2].astype("f2")
        good=dep[np.isfinite(dep)&(dep>0)]
        out.append(dict(family=spec["family"],route=key,frame=j,median_m=float(np.median(good))))
    return out

def collect(cohort):
    out=ROOT/(cohort+"-frames.csv")
    if out.is_file():return rows(out)
    if cohort in ("train","validation"):frame=historical(cohort)
    else:
        root=HERE/cohort
        if not (root/"cohort-check.json").is_file():return []
        by=defaultdict(list)
        for r in rows(HERE/"groups"/(cohort+".csv")):
            if int(r["strong"]):by[r["route"]].append(int(r["frame"]))
        jobs=[(cohort,spec,by[spec["key"]]) for spec in read(root/"routes.json")]
        with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as workers:
            frame=[r for part in workers.map(render,jobs) for r in part]
        if len(frame)!=sum(map(len,by.values())):raise ValueError(cohort)
    write_rows(out,frame)
    return rows(out)


def evaluate(cohort,groups):
    stage=int(cohort[-1]);base=HERE if stage==1 else HERE/("round"+str(stage))
    dest=base/("confirmation" if stage==1 else cohort)
    if not (dest/"gains.csv").is_file():return
    lock=read(base/"freeze.json");rgb=lock["baseline_rgb"];full=lock["selected"]["full"]
    combos=[(full,a,full,b) for a,b in PAIRS]+[(rgb,"rgb",full,"full")]
    vals={}
    for name,arm in {(a,b) for a,b,_,_ in combos}|{(a,b) for _,_,a,b in combos}:
        models=[]
        for seed in lock["seeds"]:
            sc=rows(dest/f"{name}-{arm}-{seed}"/"native.csv")
            models.append({(r["family"],r["route"],r["frame"]):float(r["mse"]) for r in sc})
        vals[name,arm]={k:float(np.mean([m[k] for m in models])) for k in groups["all"]}
    source=vals[rgb,"rgb"]
    families=sorted({k[0] for k in groups["all"]})
    denominator=np.array([np.mean([source[k] for k in groups["all"] if k[0]==f]) for f in families])
    draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    ceilings=[]
    for tag in ("under_25cm","under_5cm"):
        chosen=set(groups[tag])
        numerator=np.array([np.mean([source[k] if k in chosen else 0. for k in groups["all"] if k[0]==f]) for f in families])
        share=100*numerator.mean()/denominator.mean()
        batches=100*numerator[draws].mean(1)/denominator[draws].mean(1)
        low,high=np.quantile(batches,[.025,.975])
        residual_gain=max(0.,100*(30-share)/(100-share)) if share<100 else 0.
        ceilings.append(dict(group=tag,frames=len(chosen),total=len(groups["all"]),best_rgb=rgb,share_pct=share,
                             low=low,high=high,required_gain_other_frames_pct=residual_gain))
    write_rows(ROOT/(cohort+"-close-only-limit.csv"),ceilings)
    effects=[]
    for tag,keys in groups.items():
        if not keys:continue
        for a,b,c,d in combos:
            result=compare({k:vals[a,b][k] for k in keys},{k:vals[c,d][k] for k in keys})
            if result["families"]<2:result["low"]=result["high"]=""
            effects.append(dict(group=tag,base_model=a,base=b,model=c,arm=d,**result))
    main=next(r for r in rows(dest/"gains.csv") if r["group"]=="strong" and r["comparison"]=="all_vs_best_rgb" and r["arch"]==full)
    last=next(r for r in effects if r["group"]=="all" and (r["base_model"],r["base"],r["model"],r["arm"])==(rgb,"rgb",full,"full"))
    for name in ("gain","low","high"):np.testing.assert_allclose(last[name],float(main[name]),rtol=0,atol=2.e-8)
    write_rows(ROOT/(cohort+"-gains.csv"),effects)

def run():
    summary=[]
    for name in ("train","validation","prospective-1","prospective-2","prospective-3"):
        data=collect(name)
        if not data:continue
        groups={}
        for tag,z in (("all",np.inf),("under_25cm",.25),("under_5cm",.05)):
            selected=[r for r in data if float(r["median_m"])<z]
            groups[tag]=[(r["family"],r["route"],r["frame"]) for r in selected]
            summary.append(dict(cohort=name,group=tag,frames=len(selected),routes=len({r["route"] for r in selected}),families=len({r["family"] for r in selected})))
        if name.startswith("prospective"):evaluate(name,groups)
    write_rows(ROOT/"coverage.csv",summary)

if __name__=="__main__":
    import sys
    if "--watch" in sys.argv:
        from followup_jobs import wait_for,publish
        for marker in ("round2/prospective-2/gains.csv","prospective-3/cohort-check.json","round3/prospective-3/gains.csv"):
            wait_for(lambda:(HERE/marker).is_file() and (ROOT/"coverage.csv").is_file())
            run();publish()
    else:run()
