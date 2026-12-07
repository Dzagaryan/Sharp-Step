"""TRAIN-only scalar selection and held-out development intervals on complete trajectories."""
import argparse
import json
import numpy as np
from spatial_gate_gs import OUT,SCALES,label
from summarize_restoration_gs import aggregate

METRICS=("epe_px192","psnr_db","full_psnr_db","retention")
SIGN=np.array([-1.,1.,1.,1.])


def load(split):
    paths=sorted((OUT/split).glob("*.json"))
    required=6 if split=="calibration" else 10
    if len(paths)!=required:raise RuntimeError(f"Expected {required} {split} groups, got {len(paths)}")
    return [json.loads(p.read_text()) for p in paths]


def per_seed(row,arm):
    m=aggregate(row,arm,[0,1,2])
    m["full_psnr_db"]=float(np.mean([v["scores"][arm]["full_psnr_db"] for v in row["windows"]]))
    return np.array([np.nan if m[k] is None else m[k] for k in METRICS]),m


def select():
    rows=load("calibration")
    out={}
    raw=np.nanmean(np.stack([per_seed(r,"raw")[0] for r in rows]),axis=0)
    evidence={}
    for group,arms in (("image",["rgb"]),("motion",["S","C"])):
        byscale={}
        for a in SCALES:
            values=np.stack([per_seed(r,arm+"_"+label(a))[0] for r in rows for arm in arms])
            metrics=np.nanmean(values,axis=0);impr=(metrics-raw)*SIGN
            byscale[a]={"avg":dict(zip(METRICS,metrics)),"improvements":dict(zip(METRICS,impr)),
                        "guard":bool(impr[1]>=-.10-1e-10 and impr[2]>=-.10-1e-10 and impr[3]>=-.03-1e-10)}
        evidence[group]=byscale
        out[group]=min((a for a,d in byscale.items() if d["guard"]), key=lambda a:(byscale[a]["avg"]["epe_px192"],a))
    (OUT/"scales.json").write_text(json.dumps(out|{"by_training_scale":evidence},indent=2)+"\n")


def analyze():
    rows=load("validation")
    arms=sorted(rows[0]["windows"][0]["scores"])
    v={a:np.stack([per_seed(r,a)[0] for r in rows]) for a in arms}
    rng=np.random.default_rng(520168)
    groups={}
    for i,row in enumerate(rows):groups.setdefault(row["surface"],[]).append(i)
    inds=np.column_stack([rng.choice(ids,(9999,len(ids))) for _,ids in sorted(groups.items())])
    pairs={};draws=[];means=[]
    for arm in ("S","C"):
        delta=(v[arm]-v["raw"])*SIGN
        means.extend(np.nanmean(delta,axis=0))
        draws.append(np.nanmean(delta[inds],axis=1))
    d=np.column_stack(draws);avg=np.array(means)
    sd=np.nanstd(d,axis=0,ddof=1);use=sd>1e-13
    crit=float(np.nanquantile(np.nanmax(np.abs((d[:,use]-avg[use])/sd[use]),axis=1),.95)) if use.any() else 0.
    span=crit*np.where(use,sd,0)
    for arm,base in [(a,"raw") for a in arms if a!="raw"]+[("C","S"),("C","rgb"),("S","rgb")]:
        delta=(v[arm]-v[base])*SIGN
        e=np.nanmean(delta,axis=0);z=np.nanmean(delta[inds],axis=1)
        stats={k:dict(improvement=float(e[i]),ci95=np.nanquantile(z[:,i],[.025,.975]).tolist()) for i,k in enumerate(METRICS)}
        if base=="raw" and arm in ("S","C"):
            j=0 if arm=="S" else len(METRICS)
            for i,k in enumerate(METRICS):
                stats[k]["simultaneous_ci95"]=[e[i]-span[j+i],e[i]+span[j+i]]
        pairs[f"{arm}_vs_{base}"]=stats
    metrics={a:dict(zip(METRICS,np.nanmean(x,axis=0))) for a,x in v.items()}
    per={r["clip"]:{a:per_seed(r,a)[1] for a in arms} for r in rows}
    available=[a["raw"]["eligible"] for a in per.values()]
    coverage={"assigned":len(rows),"trajectories_with_tracks":sum(b>0 for b in available),"tracks":sum(available),
              "windows":sum(len(r["windows"]) for r in rows)}
    go={}
    for arm in ("S","C"):
        x=pairs[f"{arm}_vs_raw"]
        go[arm]=bool(coverage["trajectories_with_tracks"]>=8 and coverage["tracks"]>=100 and x["epe_px192"]["improvement"]>=.020 and
                     x["epe_px192"]["simultaneous_ci95"][0]>0 and x["full_psnr_db"]["simultaneous_ci95"][0]>=-.10 and
                     x["psnr_db"]["simultaneous_ci95"][0]>=-.10 and x["retention"]["simultaneous_ci95"][0]>=-.03)
    out=dict(scope="reused development validation; no access to previous held-out test",coverage=coverage,go=go,
             methods=metrics,paired=pairs,trajectory_metrics=per,joint_bootstrap_critical=crit,
             disposition="new confirmation required" if any(go.values()) else "no new confirmation triggered",
             mean_monocular_depth_mae_m={k:float(np.mean([r[k] for r in rows])) for k in ("depth_error_near_m","depth_error_all_m")})
    (OUT/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("select","analyze"));args=p.parse_args()
    select() if args.stage=="select" else analyze()
