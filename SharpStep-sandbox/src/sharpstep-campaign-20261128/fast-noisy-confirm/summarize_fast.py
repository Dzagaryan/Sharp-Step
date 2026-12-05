"""Commit route tables and paired inference, including the four censored frames."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
DESIGN=json.loads((HERE.parent/"image-noise-confirm/design.json").read_text())
PAIRS=(("fast_C","first_blind"),("fast_C","fast_S"),("fast_S","first_blind"),
       ("fast_C","gyro200"),("fast_S","gyro200"),("fast_C","gyro10"),("fast_S","gyro10"),
       ("gyro200","gyro10"),("first_blind","gyro200"),("first_blind","gyro10"),
       ("fast_C","slow_C"),("fast_S","slow_C"),("truth","fast_C"),("truth","first_blind"),
       ("truth","gyro200"),("fast_C","photon"),("first_blind","photon"))
METRICS=("psnr","pooled","ssim","crop8")


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        dest=csv.DictWriter(f,fieldnames=list(rows[0]));dest.writeheader();dest.writerows(rows)


def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def ci(vals):
    mu=np.mean(vals)
    half=t.ppf(.975,len(vals)-1)*np.std(vals,ddof=1)/np.sqrt(len(vals))
    return dict(delta=mu,ci95=[mu-half,mu+half],wins=int(sum(x>0 for x in vals)))


def tables(records,group,selection=None):
    table={}; routes=[]
    for record in records:
        key=record["clip"]
        obs=record["frames"] if selection is None else [x for x in record["frames"] if selection(x)]
        table[key]={}
        for name in obs[0]["metrics"]:
            m=[r["metrics"][name] for r in obs]
            metrics={k:float(np.mean([v[k] for v in m])) for k in ("psnr","ssim","crop8")}
            metrics["pooled"]=10*np.log10(255**2*sum(v["n"] for v in m)/sum(v["sse"] for v in m))
            table[key][name]=metrics
            routes.append(dict(clip=key,seed=record["seed"],profile=record["profile"],surface=record["surface"],
                               complete=record["complete"],frame_count=len(m),method=name,**metrics))
    write_csv(HERE/(group+"-routes.csv"),routes)
    means={name:{k:np.mean([v[name][k] for v in table.values()]) for k in METRICS}
           for name in routes_as_methods(table)}
    effects={}; paired=[]
    for a,b in PAIRS:
        measures={}
        for k in METRICS:
            delta=[v[a][k]-v[b][k] for v in table.values()]
            value=ci(delta)
            measures[k]=value
            lo,hi=value["ci95"]
            paired.append(dict(comparison=a+"-"+b,metric=k,routes=len(delta),
                               left=means[a][k],right=means[b][k],delta=value["delta"],
                               ci95_low=lo,ci95_high=hi,wins=value["wins"],
                               lower_above_zero=bool(lo>0),lower_above_0p20=bool(lo>.20) if k=="psnr" else "",
                               upper_below_0p20=bool(hi<.20) if k=="psnr" else ""))
        effects[a+"-"+b]=measures
    write_csv(HERE/(group+"-paired.csv"),paired)
    return dict(routes=len(records),frames=sum(len(r["frames"] if selection is None else [x for x in r["frames"] if selection(x)]) for r in records),
                means=means,effects=effects)


def routes_as_methods(table):
    return next(iter(table.values())).keys()


def main():
    records=[]
    for spec in DESIGN["clips"]:
        key=spec["clip_id"]
        rec=json.loads((HERE/"records"/(key+".json")).read_text())
        ids=[r["frame"] for r in rec["frames"]]
        assert ids==(DESIGN["frame_ids"][:11] if key=="34" else DESIGN["frame_ids"])
        assert all(r["future_check"] for r in rec["frames"])
        assert rec["seed"]==spec["seed"]
        records.append(rec)
    complete=[r for r in records if r["complete"]]
    assert len(records)==45 and len(complete)==44 and len({v["seed"] for v in records})==45
    result={k:tables(rs,k) for k,rs in (("complete44",complete),("observed45",records))}
    result["complete_history45"]=tables(records,"complete-history45",lambda fr:fr["full_history"])
    frames=[(r,fr) for r in records for fr in r["frames"]]
    assert len(frames)==671
    missing={}
    for a,b in PAIRS:
        s=math.fsum(f["metrics"][a]["psnr"]-f["metrics"][b]["psnr"] for _,f in frames)
        missing[a+"-"+b]=dict(observed_frames=671,missing=4,equal_frame_observed=s/671,
                               required_missing_mean_for_zero=-s/4,
                               required_missing_mean_for_0p20=(675*.20-s)/4)
    result["missing_sensitivity"]=missing
    write("results.json",result)
    clocks=[]
    for r,f in frames:
        clocks.append(dict(clip=r["clip"],frame=f["frame"],cutoff_s=f["cutoff_s"],last200_s=f["gyro200_last_s"],
                           age200_ms=(f["cutoff_s"]-f["gyro200_last_s"])*1000,
                           counts200=f["gyro200_count"],counts10=f["gyro10_count"],future_test=f["future_check"]))
    write_csv(HERE/"clocks.csv",clocks)


if __name__=="__main__":
    main()
