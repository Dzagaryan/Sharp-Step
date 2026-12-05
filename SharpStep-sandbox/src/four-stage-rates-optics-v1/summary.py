"""Aggregate equal-weight routes and paired route differences, with Student-t intervals."""
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent


def interval(values):
    a=np.array(values,float); a=a[np.isfinite(a)]
    if not len(a): return dict(n=0,mean=None,lo=None,hi=None)
    mean=float(a.mean())
    d=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/(len(a)**.5)) if len(a)>1 else None
    return dict(n=len(a),mean=mean,lo=mean-d if d is not None else None,hi=mean+d if d is not None else None)


def route_row(path):
    doc=json.loads(path.read_text());f=np.asarray(doc['frames'])
    col={k:f[:,i] for i,k in enumerate(doc['frame_columns'])}
    n=sum(w["full"]["n"] for w in doc["windows"])
    post=sum(col[k] for k in ("post_prediction_ns","geometry_ns","restore_and_rgb_ns"))/1e6
    common=(8+col["exposure_ms"])/2+col["wait_ms"]+post
    def route_track(key,field):
        return sum(w[key][field] for w in doc["windows"])/n if n else np.nan
    out=dict(route=doc["route"],n=n,frames=len(f),w_support=sum(w["full"]["n"]>0 for w in doc["windows"]),
             short=int((col["exposure_ms"]==8).sum()),timeouts=int(col["timeout"].sum()),
             wait_p95=float(np.percentile(col["wait_ms"],95)),
             post_p95=float(np.percentile(post,95)),thread_p95=float(np.percentile(col["post_thread_ns"]/1e6,95)),
             t95=float(np.percentile(common,95)),pre95=float(np.percentile(col["pre_ns"]/1e6,95)),
             pre_misses=int((col["pre_overrun_ms"]>0).sum()),
             raw_epe=route_track("raw","epe_sum"),full_epe=route_track("full","epe_sum"),
             raw_ret=100*route_track("raw","retained"),full_ret=100*route_track("full","retained"))
    for k in ("psnr_raw","crop8_raw","psnr_geom","crop8_geom","psnr_full","crop8_full"):
        out[k]=float(col[k].mean())
    return out


def compare(a,b):
    keys=["full_epe","full_ret","psnr_full","crop8_full","t95","wait_p95","post_p95"]
    # Positive favors A in all output columns. EPE/time should be lower, PSNR/retention higher.
    return {key:interval([(x[key]-y[key]) * (-1 if key in ("full_epe","t95","wait_p95","post_p95") else 1)
                 for x,y in zip(a,b,strict=True)]) for key in keys}


def summarize(scores_dir,out_folder):
    routes=tuple(range(51,61)); by={}
    for route in routes:
        for p in sorted((scores_dir/str(route)).glob("*.json")):
            by.setdefault(p.stem,[]).append(route_row(p))
    assert all([r["route"] for r in group]==list(routes) for group in by.values())
    variants={}
    for tag,group in by.items():
        variants[tag]={k:interval([x[k] for x in group]) for k in group[0] if k!="route"}
    contrasts={}
    table=[]
    for tag,group in by.items():
        mode,policy,suffix=tag.split("_",2)
        if mode=="A":continue
        prefix="A_"+policy+"_200-200-200_d0_p0"
        if prefix not in by:continue
        iq=compare(by[prefix],group)
        speed=iq['t95']['lo']>=5
        quality=(iq['full_epe']['lo']>=-.020 and iq['full_ret']['lo']>=-3
                 and iq['psnr_full']['lo']>=-.10 and iq['crop8_full']['lo']>=-.10)
        contrast=dict(pair=prefix+" vs "+tag,delta=iq,quality_bounds=quality,rgb_time_bound=speed)
        contrasts[tag]=contrast
        row=dict(comparator=tag,quality_gate=int(quality),rgb_time_gate=int(speed))
        for key in iq:
            for f in ("mean","lo","hi"): row[key+"_"+f]=iq[key][f]
        table.append(row)
    out_folder.mkdir(parents=True,exist_ok=True)
    payload=dict(variants=variants,contrasts=contrasts,interval="Paired route mean, two-sided unadjusted 95% Student t",support_by_route=[(r['route'],r['n'],r['w_support']) for r in next(iter(by.values()))])
    (out_folder/"results.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    if table:
        with (out_folder/"comparisons.csv").open("w") as fp:
            w=csv.DictWriter(fp,fieldnames=table[0]);w.writeheader();w.writerows(table)
    return payload


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--scores",type=Path,default=HERE/"scores");parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args();summarize(args.scores,args.out)
