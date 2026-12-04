"""Route-paired inference for the registered joint SharpStep live-simulation target."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from render import write_json

REPS=9999

def read_json(path):
    return json.loads(path.read_text())

def package(root, design, summary):
    out={}
    for capture,restoration in design["arms"]:
        name=f"{capture}-{restoration}"
        records=[r for r in summary["trials"] if r["arm"]==name]
        assert [r["clip"] for r in records]==[r["clip_id"] for r in design["clips"]]
        qualities=[];ages=[];timely=[];no_support=[]
        for r in records:
            metrics=r["live_camera"]["output"]
            n=metrics["eligible_tracks"]
            if n==0:
                no_support.append(r["clip"])
            qualities.append([metrics[k] if metrics[k] is not None else np.nan for k in
                              ("endpoint_px_at_192","retained_fraction","mean_frame_psnr_db")])
            log=read_json(root/r["clip"]/str(r["light"])/name/"vision/controller.json")
            ages.append([(f["used_s"]-f["center_s"])*1000 if f["used_s"] is not None else np.inf for f in log["rows"]])
            assert r["assessed"]==r["n_intended"]
            timely.append(r["on_time"]/r["n_intended"])
        out[name]=(np.array(qualities),np.array(ages),np.array(timely),no_support)
    return out

def estimates(source,pick):
    estim={}
    for arm,(quality,age,timely,_) in source.items():
        # Keep scheduled but unused frames as +infinity in the age order statistic.
        ages=age[pick].reshape(len(pick),-1)
        rank=int(np.ceil(.95*ages.shape[1]))-1
        p95=np.partition(ages,rank,axis=1)[:,rank]
        estim[arm]=np.column_stack((np.nanmean(quality[pick],axis=1),p95,np.mean(timely[pick],axis=1)))
    return estim

def contrasts(vals, primary):
    c=vals[primary]
    columns={"age_margin_ms":1000/30-c[:,3],"timeliness_margin_fraction":c[:,4]-.95}
    rivals=[k for k in vals if k!=primary and not k.endswith("photon_c")]
    speed_gains,speed_names=[],[]
    acc_gains,acc_names=[],[]
    for rival in rivals:
        v=vals[rival]
        gain=v[:,0]-c[:,0];ret=c[:,1]-v[:,1];psnr=c[:,2]-v[:,2];age=v[:,3]-c[:,3]
        for label,value in (("epe_gain",gain),("retention_gain",ret),("psnr_gain",psnr),("age_gain_ms",age)):
            columns[rival+"/"+label]=value
        quality_eligible=(gain<=.020)&(ret<=.03)&(psnr<=.10)
        time_eligible=(age<=1.+1e-8)&(v[:,3]<=1000/30+1e-8)
        speed_gains.append(np.where(quality_eligible,age,np.inf))
        speed_names.append(rival)
        acc_gains.append(np.where(time_eligible,gain,np.inf))
        acc_names.append(rival)
    acc_gains=np.stack(acc_gains)
    speed_gains=np.stack(speed_gains)
    a=acc_gains.argmin(axis=0)
    idx=np.arange(len(c))
    ag=acc_gains[a,idx]; sg=speed_gains.min(axis=0)
    has_accuracy=np.isfinite(ag); has_speed=np.isfinite(sg)
    # An empty comparator frontier cannot support any positive claim.
    columns["strongest_epe_gain"]=np.where(has_accuracy,ag,np.nan)
    columns["fastest_age_gain_ms"]=np.where(has_speed,sg,np.nan)
    rv=np.stack([vals[k] for k in rivals])[a,idx]
    columns["strongest_retention_gain"]=np.where(has_accuracy,c[:,1]-rv[:,1],np.nan)
    columns["strongest_psnr_gain"]=np.where(has_accuracy,c[:,2]-rv[:,2],np.nan)
    return columns,{"accuracy":acc_names[a[0]] if has_accuracy[0] else None,
                    "speed":speed_names[speed_gains[:,0].argmin()] if has_speed[0] else None}

def finite(v):
    return float(v) if np.isfinite(v) else None

def main(root):
    d=read_json(root/"design.json"); summary=read_json(root/"summary.json")
    arm="-".join(d["primary"])
    data=package(root,d,summary)
    n=len(d["clips"]); assert n==12 and len(summary["trials"])==len(d["arms"])*n
    pick=np.arange(n)[None,:]
    terrain=np.array([r["surface"] for r in d["clips"]])
    rng=np.random.default_rng(265902)
    boots=np.column_stack([rng.choice(ids,(REPS,len(ids))) for s in sorted(set(terrain))
                           if len(ids:=np.flatnonzero(terrain==s))])
    vals=estimates(data,pick)
    obs,reference=contrasts(vals,arm)
    boot,_=contrasts(estimates(data,boots),arm)
    keys=list(obs)
    B=np.column_stack([boot[k] for k in keys]); O=np.array([obs[k][0] for k in keys])
    complete=np.isfinite(B).all(axis=0)&np.isfinite(O)
    scale=np.full(len(keys),np.nan); scale[complete]=np.std(B[:,complete],axis=0,ddof=1)
    variable=complete&(scale>1e-10)
    critical=float(np.quantile(np.max(np.abs((B[:,variable]-O[variable])/scale[variable]),axis=1),.95)) if variable.any() else 0.
    intervals={k:{"estimate":finite(O[j]),"lower":finite(O[j]-critical*scale[j]),
                  "upper":finite(O[j]+critical*scale[j]),"finite_bootstrap_samples":int(np.isfinite(B[:,j]).sum())} for j,k in enumerate(keys)}
    failures=data[arm][3]
    full_success=sum(r>=1-1e-12 for r in data[arm][2])
    # A conservative extra gate prevents a zero-width cluster bootstrap when all episodes succeed.
    alpha=.05/3
    frac_lower=float(beta.ppf(alpha,full_success,n-full_success+1)) if full_success else 0.
    gates={}
    for k,threshold in (("age_margin_ms",0.),("fastest_age_gain_ms",5.),("timeliness_margin_fraction",0.),
                        ("strongest_epe_gain",.020),("strongest_retention_gain",-.03),("strongest_psnr_gain",-.10)):
        ci=intervals[k]
        empty=ci["lower"] is None or (k.startswith("strongest") and any(r[3] for r in data.values()))
        ok=not empty and ci["lower"]>=threshold-1e-8
        excluded=not empty and ci["upper"]<threshold-1e-8
        if k=="timeliness_margin_fraction" and ok and full_success==n and frac_lower<.95:
            ok=False
        gates[k]="supported" if ok else ("excluded" if excluded else "inconclusive")
    names=["endpoint_px192","retained_fraction","psnr_db","p95_age_ms","fraction_before_action_deadline"]
    metrics={a:dict(zip(names,[finite(x) for x in m[0]])) for a,m in vals.items()}
    out={"domain":"independent PhysX Go2 visual pointing, 1000 e−/8ms, three calibrated steering phases",
         "trials":len(summary["trials"]),"episodes":n,"n_planned_frames_per_arm":n*d["frames"],"primary":arm,
         "method":"9999 paired stratified route resamples; max standardized absolute deviation; eligibility recomputed within each replicate",
         "max_z":critical,"metrics":metrics,"selected_references":reference,"simultaneous_95":intervals,"gates":gates,
         "no_track_support":{k:v[3] for k,v in data.items()},"all_on_time_routes_primary":int(full_success),
         "lower_probability_entire_route_on_time":frac_lower,
         "joint":"supported" if all(v=="supported" for v in gates.values()) else ("excluded" if "excluded" in gates.values() else "inconclusive")}
    write_json(root/"joint-verdict.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("root",type=Path);main(p.parse_args().root)
