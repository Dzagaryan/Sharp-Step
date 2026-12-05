import argparse,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def quant(v):return None if not len(v) else float(np.quantile(v,.95,method="inverted_cdf"))
def p95age(xs):
    val=quant([np.inf if v is None else v for v in xs])
    return val if val is not None and np.isfinite(val) else None
def groups(rows):
    vals=list(rows);ws=[w for v in vals for w in v["video"]["windows"] if not w["tail"]];support=sum(w["eligible"] for w in ws)
    metrics={k:float(np.mean([x for v in vals for x in v["video"]["quality_by_frame"]["available"][k]])) for k in ("full_db","crop_db")}
    for k in ("epe","retention"):
        metrics[k]=sum(w["eligible"]*w["scores"]["available"][k] for w in ws if w["eligible"])/support if support else None
    margins=[x for r in vals for x in r["pre_margin_ms"]]
    ages=[x for v in vals for x in v["common_age_ms"]]
    observer=[x for v in vals for x in v["observer_ms"]]
    leads=[x for v in vals for x in v["lead_ms"]];grid=[x for v in vals for x in v["lead_scheduled_ms"]]
    return dict(quality=metrics,supported=sum(w["eligible"]>0 for w in ws),windows=len(ws),endpoints=support,
        own_ack_p95=p95age([x for v in vals for x in v["pace"]["observed_age_ms"]]),common_p95=p95age(ages),
        ack=sum(x is not None for x in ages),within_period=sum(x is not None and x<=1000/30 for x in ages),
        physical_twins=sum(v["exact_twin"] for v in vals),stops=sum(v["stop"] is not None for v in vals),timely=sum(v["timely"] for v in vals),
        false_routes=sum(bool(v["false_frames"]) for v in vals),pace=sum(v["pace"]["eligible"] for v in vals),runs=len(vals),
        fps=[min(v["pace"]["fps"] for v in vals),max(v["pace"]["fps"] for v in vals)],
        debt_p95_max=max(v["pace"]["debt_p95_ms"] for v in vals),
        stages={k:quant([x for v in vals for x in v["stages_ms"][k]]) for k in vals[0]["stages_ms"]},
        observer_calls=len(observer),observer_p95=quant(observer),observer_median=float(np.median(observer)) if observer else None,observer_total_ms=sum(observer),
        source_uses=len(leads),cold=2*len(vals) if observer else 0,unavailable=sum(len(v["source_misses"]) for v in vals),
        min_actual_lead_ms=min(leads,default=None),min_scheduled_lead_ms=min(grid,default=None),
        gs8=sum(v["programmed_ms"].count(8) for v in vals),gs20=sum(v["programmed_ms"].count(20) for v in vals),
        pre_done_before_open=sum(v>=0 for v in margins),assigned=len(ages),
        programming_fallback=sum(len(v["program_fallback"]) for v in vals),fallback_noise_tiles=sum(v["shot_fallback_tiles"] for v in vals))
def pair(ref,test):
    dr=ref["stop"];dt=test["stop"]
    fork=None
    if ref["hashes"]!=test["hashes"]:
        assert (dr or {}).get("tick")!=(dt or {}).get("tick")
        fork=min(x["tick"] for x in (dr,dt) if x)/50
    common=[i for i in range(102) if fork is None or (i+.5)/30-.006+max(ref["programmed_ms"][i],test["programmed_ms"][i])/2000<fork-1e-9]
    w=[(a,b) for a,b in zip(ref["video"]["windows"],test["video"]["windows"],strict=True) if a["first"]+11 in common and not a["tail"]]
    for a,b in w:
        assert a["reference_sha"]==b["reference_sha"] and a["eligible"]==b["eligible"]
    support=sum(a["eligible"] for a,b in w)
    epe=sum(a["eligible"]*(a["scores"]["available"]["epe"]-b["scores"]["available"]["epe"]) for a,b in w if a["eligible"])/support if support else None
    d={k:float(np.mean([test["video"]["quality_by_frame"]["available"][k][i]-ref["video"]["quality_by_frame"]["available"][k][i] for i in common])) for k in ("full_db","crop_db")}
    slots=list(zip(ref["perceived_slots"],test["perceived_slots"],strict=True))
    return dict(common_frames=len(common),fork_native_s=fork,common_exposure=sum(ref["programmed_ms"][i]==test["programmed_ms"][i] for i in common),
        differing_decisions=sum(ref["decision_labels"][i]!=test["decision_labels"][i] for i in common),
        common_3d_windows=len(w),endpoints=support,common_epe_gain=epe,common_psnr_gain_db=d,
        earlier=sum(a is not None and b is not None and b<a for a,b in slots),same=sum(a is not None and b==a for a,b in slots),
        later=sum(a is not None and b is not None and b>a for a,b in slots),unpaired=sum(a is None or b is None for a,b in slots))
def main(base,score_dir,out,original=None):
    design=read(base/"design.json");data={tuple(row):read(score_dir/("-".join(row)+".json")) for row in design["order"]}
    free=design.get("no_observer",False);group={};pairs={};paths={}
    for name,b,arm,kind in data:
        row=data[name,b,arm,kind]
        paths["/".join((name,arm,kind))]={key:row[key] for key in ("programmed_ms","source_misses","program_fallback","timely","first_red","stop","false_frames","extra_cm","last_safe","omit_extra_cm","exact_twin","pace")}
    for light in (50,5000):
        for kind in ("stop","go"):
            for arm in (["F20_50"] if light==50 else ["F8_5000"]) if free else [f"{a}_{light}" for a in ("F8","F20","L")]:
                rows=[v for (n,b,a,m),v in data.items() if arm==a and kind==m];key=f"{arm}/{kind}"
                group[key]=groups(rows)
                comparisons=["L_"+str(light)] if not free and arm[0]=="F" else ([arm,"L_"+str(light)] if free else [])
                for other in comparisons:
                    rr={};take=[];baseline=[]
                    for n,b in design["assignments"]:
                        r=data[(n,b,arm,kind)];v=read(original/("-".join((n,b,other,kind))+".json")) if free else data[n,b,other,kind]
                        rr[n]=pair(r,v);baseline.append(r);take.append(v)
                    x,y=groups(baseline),groups(take);nk=key+" → "+other+("(observed)" if free else "")
                    pairs[nk]=dict(ref=arm,other=other,kind=kind,states=rr,gain_ms=x["common_p95"]-y["common_p95"] if x["common_p95"] is not None and y["common_p95"] is not None else None,
                        delta_full_db=y["quality"]["full_db"]-x["quality"]["full_db"],delta_crop_db=y["quality"]["crop_db"]-x["quality"]["crop_db"],
                        earlier=sum(v["earlier"] for v in rr.values()),same=sum(v["same"] for v in rr.values()),later=sum(v["later"] for v in rr.values()),
                        matched_epe_gain=sum(v["common_epe_gain"]*v["endpoints"] for v in rr.values() if v["endpoints"])/sum(v["endpoints"] for v in rr.values()) if any(v["endpoints"] for v in rr.values()) else None)
    counts=dict(streams=len(data),frames=sum(v["replayed_raw"] for v in data.values()),optical=sum(v["subsamples"] for v in data.values()),
        acks=sum(sum(x is not None for x in v["common_age_ms"]) for v in data.values()),actual_actors=sum(v["actor_count"] for v in data.values()),
        twins=sum(v["exact_twin"] for v in data.values()),pace=sum(v["pace"]["eligible"] for v in data.values()),
        timely=sum(v["timely"] for v in data.values()),false=sum(bool(v["false_frames"]) for v in data.values()))
    (out/"results.json").write_text(json.dumps(dict(counts=counts,groups=group,pairs=pairs,routes=paths),indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--base",type=Path,default=HERE);ap.add_argument("--scores",type=Path,default=HERE/"scores");ap.add_argument("--out",type=Path,default=HERE);ap.add_argument("--original",type=Path);a=ap.parse_args();main(a.base,a.scores,a.out,a.original)
