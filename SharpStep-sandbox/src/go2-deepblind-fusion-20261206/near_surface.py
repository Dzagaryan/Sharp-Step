"""Count optically close geometry, its contribution to RGB error, and bias from clipped depth."""
import csv
import numpy as np
from development_inputs import DevelopmentInputs
from convergence_validation import compare,load_frames,PAIRS
from study_data import HERE,ARMS,motion_maps,write_rows
from screen import configure

ROOT=HERE/"near-surface"
ys,xs=np.meshgrid(np.linspace(4,102,7).round().astype(int),np.linspace(4,186,9).round().astype(int),indexing="ij")
pixels=np.stack((2*xs,2*ys,np.ones_like(xs)),axis=0).reshape(3,-1)

def trace_errors(z,maps,rotation):
    z=z[ys,xs].ravel()
    valid=np.isfinite(z)&(z>0)
    z=np.where(valid,z,1.)
    rot=rotation@pixels
    shift=1.5*((maps-rotation)@pixels)
    exact=rot+shift/z;clipped=rot+shift/z.clip(.25,12.5)
    valid&=(exact[:,2,:]>1.e-6).all(0)&(clipped[:,2,:]>1.e-6).all(0)
    if not valid.any():return 0,"",""
    a=exact[:,:2,valid]/exact[:,2:3,valid];b=clipped[:,:2,valid]/clipped[:,2:3,valid]
    length=np.linalg.norm(np.diff(a,axis=0),axis=1).sum(0)
    err=np.square(a-b).sum(1).mean()
    return int(valid.sum()),float(length.mean()),float(err)


def collect(split):
    d=DevelopmentInputs(split);cache={};out=[]
    for i,j in d.new_hard:
        r=d.routes[i]
        if i not in cache:
            poses=r.truth.copy();m=motion_maps(poses,False)[:,::2];poses[:,:,:3]=0
            cache[i]=m,motion_maps(poses,False)[:,::2]
        full,rotation=cache[i]
        dep=d.depth[i][j].astype("f4")
        positive=dep[np.isfinite(dep)&(dep>0)]
        if len(positive)==0:raise ValueError((r.r["key"],j))
        valid,length,err=trace_errors(dep,full[j],rotation[j])
        out.append(dict(family=r.r["family"],route=r.r["key"],frame=j,median_depth=float(np.median(positive)),
                        pixels_outside_old_range=np.mean((positive<.25)|(positive>12.5)),
                        valid_rays=valid,physical_path_px=length,squared_projection_error=err))
    write_rows(ROOT/(split+"-frames.csv"),out)
    return out


def subsets(rows):
    return {"all":rows,"under_25cm":[r for r in rows if r["median_depth"]<.25],
            "under_5cm":[r for r in rows if r["median_depth"]<.05],"at_least_25cm":[r for r in rows if r["median_depth"]>=.25]}


def summarize():
    configure();coverage=[];effects=[]
    for split in ("train","development_validation"):
        raw=collect(split)
        for group,part in subsets(raw).items():
            f=sorted({r["family"] for r in part})
            usable=[r for r in part if r["valid_rays"]]
            def fam_mean(records,key):
                families=sorted({r["family"] for r in records})
                return np.mean([np.mean([r[key] for r in records if r["family"]==fam]) for fam in families]) if families else ""
            v=fam_mean(usable,"squared_projection_error")
            coverage.append(dict(split=split,group=group,frames=len(part),routes=len({r["route"] for r in part}),families=len(f),
                                 rays_in_front=sum(r["valid_rays"] for r in part),rays_total=63*len(part),
                                 physical_path_px=fam_mean(usable,"physical_path_px"),depth_clip_rms_px=np.sqrt(v) if v!="" else "",
                                 mean_pixels_outside_fraction=fam_mean(part,"pixels_outside_old_range")))
        if split=="train":continue
        scores={arm:load_frames(HERE/"long-budget/maneuver-validation"/("long-budget-usr-"+arm+".csv")) for arm in ARMS}
        key=lambda r:(r["family"],r["route"],str(r["frame"]))
        total=scores["rgb"];families=sorted({k[0] for k in total})
        counts={f:sum(k[0]==f for k in total) for f in families}
        total_mse=sum(v/counts[k[0]] for k,v in total.items())
        if set(map(key,raw))!=set(total):raise ValueError("Mismatched full strong population")
        for group,part in subsets(raw).items():
            keys=list(map(key,part));f=sorted({k[0] for k in keys})
            if not keys:continue
            percent=100*sum(total[k]/counts[k[0]] for k in keys)/total_mse
            for a,b in PAIRS:
                result=compare({k:scores[a][k] for k in keys},{k:scores[b][k] for k in keys})
                if len(f)<2:result["low"]=result["high"]=""
                effects.append(dict(group=group,base=a,arm=b,rgb_total_mse_pct=percent,**result))
    write_rows(ROOT/"coverage.csv",coverage);write_rows(ROOT/"gains.csv",effects)

if __name__=="__main__":summarize()
