"""Freeze a causal GS8/GS20 policy from the development turn videos."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fast-imu"))
import motion
from score import dataframe, describe, metrics
from motion_pilot import projected_pixels

DEV_IMAGES=motion.RUNS/"north-star-fast-turn-preview-optics-dev-v1/images"
METHODS=("sensor","plan","truth")


def optical_score(poses):
    variances=[]
    for duration in (.008,.020):
        offsets=((np.arange(48)+.5)/48-.5)*duration
        lo=np.searchsorted(motion.NODES,offsets,side="right")-1
        fraction=(offsets-motion.NODES[lo])/.005
        fine=(1-fraction)[None,:,None]*poses[:,lo,:]+fraction[None,:,None]*poses[:,lo+1,:]
        uv=projected_pixels(fine,1.)
        variances.append(np.mean(np.sum((uv-uv.mean(1,keepdims=True))**2,axis=-1),axis=(1,2)))
    return variances[1]-variances[0]


def forecast(streams,centers,receipt,head):
    cut=motion.cutoffs(centers,"pre")
    ready=motion.features(streams,centers,cut,"fast")
    base,reg,gains=head
    s=motion.sensor(ready,base,gains)
    correction=motion.evaluate_head(motion.plan_features(centers,cut,ready[2],receipt),reg)
    return {"sensor":optical_score(s),"plan":optical_score(s+correction),
            "truth":optical_score(motion.truth(streams,centers))}


def image_metrics(rgb,sharp):
    p,s=metrics(rgb,sharp)
    diff=rgb[8:-8,8:-8].astype("f8")-sharp[8:-8,8:-8]
    return {"psnr":p,"ssim":s,"crop8":float(10*np.log10(255**2/np.mean(diff*diff)))}


def cases(development):
    source=motion.DEV if development else motion.TEST
    head=motion.load_heads()["fast","pre"]
    records=[]
    for spec in motion.read(source/"design.json")["clips"]:
        clip=spec["clip_id"]
        work=source/"physical"/clip
        data=motion.load_streams(work/"physics/trajectory.npz",0)
        receipt=motion.packet(work)
        if development:
            frames=list(range(9,150))
            start=48
            bankdir=DEV_IMAGES/clip
            bank={k:np.load(bankdir/(k+".npy"),mmap_mode="r") for k in ("sharp","photon8","photon20")}
        else:
            journal=motion.read(source/"scores"/(clip+".json"))["rows"]
            frames=[r["frame"] for r in journal]
            start=spec["first_frame"]
            bank=np.load(source/"images"/f"{clip}.npz")
        centers=(np.asarray(frames)+.5)/30
        if not development:
            np.testing.assert_allclose(centers,[r["center"] for r in journal],atol=1e-12,rtol=0)
            np.testing.assert_allclose(motion.cutoffs(centers,"pre"),[r["lock"] for r in journal],atol=1e-12,rtol=0)
        scores=forecast(data,centers,receipt,head)
        for j,i in enumerate(frames):
            row=dict(family=spec["family"],clip=clip,frame=i,position=i-start+1)
            row.update({k:float(v[j]) for k,v in scores.items()})
            im=bank["sharp"][i] if development else bank[f"sharp_{i}"]
            for ms in (8,20):
                rgb=bank[f"photon{ms}"][i] if development else bank[f"photon_{i}_{ms}"]
                for name,val in image_metrics(rgb,im).items():
                    row[f"{name}{ms}"]=val
            records.append(row)
        if not development:bank.close()
        print(clip,flush=True)
    return records


def threshold(rows,key):
    x=np.array([r[key] for r in rows])
    quality8=np.array([r["psnr8"] for r in rows])
    quality20=np.array([r["psnr20"] for r in rows])
    unique=np.unique(x)
    cut=np.r_[-1e308,(unique[1:]+unique[:-1])/2,1e308]
    means=np.array([np.where(x>v,quality8,quality20).mean() for v in cut])
    best=np.flatnonzero(np.isclose(means,means.max(),rtol=0,atol=1e-12))[-1]
    return float(cut[best])


def choices(row,thr):
    predicted={k:8 if row[k]>thr[k] else 20 for k in METHODS}
    predicted["sensor_at_plan"]=8 if row["sensor"]>thr["plan"] else 20
    predicted["plan_at_sensor"]=8 if row["plan"]>thr["sensor"] else 20
    return {**predicted,"fixed8":8,"fixed20":20,"oracle":8 if row["psnr8"]>row["psnr20"] else 20}


def summarize(rows,thr):
    decisions=[choices(r,thr) for r in rows]
    groups=sorted({r["family"] for r in rows})
    vals={}
    for key in decisions[0]:
        vals[key]={m: np.array([np.mean([r[m+str(d[key])] for r,d in zip(rows,decisions) if r["family"]==g])
                                for g in groups]) for m in ("psnr","ssim","crop8")}
    comparisons={}
    for a,b in [("plan","sensor"),("plan","fixed8"),("plan","fixed20"),("plan","sensor_at_plan"),
                ("plan_at_sensor","sensor"),("truth","sensor"),("oracle","fixed8"),("oracle","fixed20"),
                ("oracle","sensor"),("oracle","plan"),("sensor","fixed8"),("sensor","fixed20")]:
        changed=[(r,d) for r,d in zip(rows,decisions) if d[a]!=d[b]]
        diff=[r["psnr"+str(d[a])]-r["psnr"+str(d[b])] for r,d in changed]
        comparisons[a+"-"+b] = dict(metrics={m:describe(vals[a][m]-vals[b][m]) for m in vals[a]},
              changed=len(changed),wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),
              mean_changed_db=float(np.mean(diff)) if diff else None)
    return dict(count=len(rows),families=groups,
                policies={k:dict(gs8=sum(d[k]==8 for d in decisions),
                                 **{m:float(v.mean()) for m,v in values.items()}) for k,values in vals.items()},
                comparisons=comparisons)


def main(phase):
    if phase=="train":
        rows=cases(True)
        assert len(rows)==1269
        subsets={"full":rows,"window":[r for r in rows if 1<=r["position"]<=12]}
        fit={k:{m:threshold(sub,m) for m in METHODS} for k,sub in subsets.items()}
        motion.write(HERE/"thresholds.json",fit)
        motion.write(HERE/"train.json",{name:summarize(subsets[name],thr) for name,thr in fit.items()})
        dataframe(HERE/"train.csv",rows)
    else:
        fit=motion.read(HERE/"thresholds.json")
        rows=cases(False)
        assert len(rows)==54
        allresults={}
        for name,thr in fit.items():
            allresults[name]={subset:summarize(sel,thr) for subset,sel in
                              [("all",rows),("first",[r for r in rows if r["position"]==1]),
                               ("second",[r for r in rows if r["position"]==2])]}
        for row in rows:
            row.update({f"selected_{k}":v for k,v in choices(row,fit["full"]).items()})
        dataframe(HERE/"test.csv",rows)
        motion.write(HERE/"results.json",allresults)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["train","test"])
    main(p.parse_args().phase)
