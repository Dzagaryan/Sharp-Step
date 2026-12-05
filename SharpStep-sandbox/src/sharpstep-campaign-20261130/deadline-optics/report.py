from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
WIDTH=("on_time_pct","buffer_nonempty_pct","current_full_db","cur_crop_db","buffer_full_db","buffer_crop_db","visible_track_epe",
    "rgb_ready_within_pct","geo_coverage_pct","valid_feature_pct")
@lru_cache(maxsize=32)
def blank(key,start):
    with np.load(HERE.parent/"fast-confirm/images"/key/f"{start}.npz") as z:
        a=z["sharp"][-12:].astype("f4")
        return 10*np.log10(255**2/np.maximum(np.stack([(a*a).mean((1,2,3)),(a[:,8:-8,8:-8]**2).mean((1,2,3))],1),.01))
def rows(records):
    out=[]
    for z in records:
        _,key,start,l,adc,arm=z["job"]
        for q,vision in zip(z["frames"],z["vision"]):
            first=q["first"]
            used=first is not None and (first-q["center"])<=1e9/30
            received=q["delivered"] if q["delivered"] is not None else blank(key,start)[q["frame"]]
            out.append((key,[100.*used,100.*(q["selected"]>=0),*q["psnr"],*received,
                np.nan if q["epe"] is None else q["epe"],100.*(vision["done"]-q["center"]<=1e9/30),
                100.*(q["epe"] is not None),100.*vision["valid"]],np.inf if first is None else (first-q["center"])/1e6,
                (vision["done"]-q["center"])/1e6,(vision["done"]-vision["read"])/1e6))
    return out
def metrics(rr):
    keys=sorted(set(r[0] for r in rr));yielded=[]
    for k in keys:
        v=np.asarray([r[1] for r in rr if r[0]==k])
        with np.errstate(invalid="ignore",divide="ignore"):
            yielded.append(np.nansum(v,0)/np.isfinite(v).sum(0))
    return keys,np.stack(yielded)
def finite(values):
    return [float(v) if np.isfinite(v) else None for v in values]
def contrast(left,right):
    x=left[:,None]-np.stack(list(right.values()),1)
    x[:,:,6]*=-1
    idx=np.random.default_rng(99823).integers(len(x),size=(12000,len(x)))
    def avg(a):
        return np.nansum(a,axis=1)/np.isfinite(a).sum(axis=1).clip(1)
    boots=np.vstack([avg(x[ii]).min(1) for ii in np.array_split(idx,60)])
    point=avg(x[None]).min(1)[0]
    return dict(gain=finite(point),ci=[finite(v) for v in np.quantile(boots,[.025,.975],axis=0).T])
def main(all_fixed):
    all_rows=[json.loads(p.read_text()) for p in (HERE/"test").glob("*/*.json")]
    schedule=json.loads((HERE/"schedule.json").read_text());result=dict(columns=WIDTH,groups={})
    for l in (50,200):
        for adc in (2,14):
            choose=schedule[str(l)][str(adc)]
            primary=list(dict.fromkeys(["phase","phase_photon",choose["best_fixed"],choose["best_photon"],"20-video","4-photon"]))
            methods=primary if not all_fixed else ["phase","phase_photon"]+[f"{s}-{m}" for s in (4,8,12,20) for m in ("photon","rgb","video")]
            summary={};by_route={}
            for arm in methods:
                records=[z for z in all_rows if z["job"][3:]==[l,adc,arm]]
                assert len(records)==24,(l,adc,arm,len(records))
                data=rows(records);keys,arr=metrics(data);assert len(keys)==12
                by_route[arm]=arr
                ages=[r[2] for r in data];colors=[r[3] for r in data];costs=[r[4] for r in data]
                age=np.quantile(ages,.95,method="inverted_cdf")
                summary[arm]=dict(means=finite(np.nanmean(arr,axis=0)),frames=len(ages),
                    first_ms_p95=float(age) if np.isfinite(age) else None,
                    never_used=int(np.isinf(ages).sum()),rgb_ready_ms_p95=float(np.percentile(colors,95)),
                    operator_ms_p95=float(np.percentile(costs,95)),motor_packets=sum(len(v["motor"]) for v in records),
                    earliest_latch_margin_ms=min(f["close_latch_margin_ms"] for v in records for f in v["frames"]))
            result["groups"][f"{l}/{adc}"]=dict(fixed=choose["best_fixed"],best_photon=choose["best_photon"],methods=summary,
                vs_frozen=contrast(by_route["phase"],{choose["best_fixed"]:by_route[choose["best_fixed"]]}),
                vs_phase_photon=contrast(by_route["phase"],{"phase_photon":by_route["phase_photon"]}),
                vs_best_fixed=contrast(by_route["phase"],{m:v for m,v in by_route.items() if not m.startswith("phase")}))
    name="all-results.json" if all_fixed else "primary-results.json"
    (HERE/name).write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main("--all" in sys.argv)
