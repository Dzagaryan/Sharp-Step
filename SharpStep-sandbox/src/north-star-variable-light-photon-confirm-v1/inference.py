"""Bootstrap complete starts, preserving both returns of each 50 Hz action clock."""
import argparse,importlib.util,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("frozen_light_grouping",ROOT.parent/"north-star-observed-light-live-dev-v1/summarize.py")
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
def finite(x):
    v=float(x)
    return v if np.isfinite(v) else None
def write(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+"\n")
def pct(x,p):
    return finite(np.quantile(x,p,method="inverted_cdf"))
def p95_boot(rows,counts):
    vals=np.asarray([[np.inf if x is None else x for x in r] for r in rows])
    n,width=vals.shape
    cls=np.broadcast_to(np.arange(n)[:,None],vals.shape).ravel()
    ix=np.argsort(vals.ravel(),kind="stable")
    ordered=vals.ravel()[ix]
    cdf=np.cumsum(np.eye(n,dtype="i2")[cls[ix]],axis=0,dtype="i2")
    rank=int(np.ceil(.95*width*n))
    def calc(ws):
        lo=np.zeros(len(ws),dtype="i4");hi=np.full(len(ws),len(ordered)-1,dtype="i4")
        while np.any(lo<hi):
            mid=(hi+lo)//2
            enough=np.einsum("ij,ij->i",cdf[mid],ws)>=rank
            lo=np.where(enough,lo,mid+1);hi=np.where(enough,mid,hi)
        return ordered[lo]
    out=calc(counts)
    for i in (0,1,17,len(counts)-1):
        source=vals[np.repeat(np.arange(n),counts[i])].ravel()
        assert out[i]==np.quantile(source,.95,method="inverted_cdf")
    return np.quantile(vals.ravel(),.95,method="inverted_cdf"),out
def row_metric(xs,weights):
    x=np.asarray([np.nan if v is None else v for v in xs])
    ok=np.isfinite(x);observed=float(x[ok].mean()) if ok.any() else None
    den=weights[:,ok].sum(axis=1)
    boots=np.divide(weights[:,ok]@x[ok],den,out=np.full(len(den),np.nan),where=den>0)
    return observed,boots[den>0],int(ok.sum())
def paired(ref,test):
    v=old.pair(ref,test);w=[(x,y) for x,y in zip(ref["video"]["windows"],test["video"]["windows"],strict=True)
                              if not x["tail"] and x["first"]+11<v["common_frames"]]
    den=v["endpoints"];assert sum(x["eligible"] for x,y in w)==den
    delta=sum(x["eligible"]*(y["scores"]["available"]["retention"]-x["scores"]["available"]["retention"]) for x,y in w if x["eligible"])/den if den else None
    return dict(**v,retention_gain=delta)
def group(rows):
    z=old.groups(rows);z["same_slot_excess"]=sum(x["pace"]["extra_packets_in_shared_slot"] for x in rows);z["geometry_valid"]=sum(x["geometry"]["valid"] for x in rows)
    z["all_event_positive"]=sum(x["positive"] for x in rows)
    z["route_balanced_full"]={k:float(np.mean([np.mean(x["video"]["quality_by_frame"]["available"][k]) for x in rows])) for k in ("full_db","crop_db")}
    return z
def main(scores,out):
    d=read(ROOT/"design.json");names=[x[0] for x in d["assignments"]];n=len(names);assert n==12
    rng=np.random.default_rng(d["bootstrap_seed"]);sample=rng.integers(n,size=(d["bootstrap_n"],n))
    weights=np.sum(sample[:,:,None]==np.arange(n),axis=1,dtype="i2")
    data={}
    for route,branch,arm,kind in d["order"]:data[route,arm,kind]=read(scores/("-".join((route,branch,arm,kind))+".json"))
    fraction=d["alpha"]/d["primary_gates"];allg={};ages={};cs={};routes={}
    for k in ("stop","go"):
        for arm in d["arms"]:
            rows=[data[nm,arm,k] for nm in names];g=group(rows);allg[k+"/"+arm]=g
            value,boots=p95_boot([x["common_age_ms"] for x in rows],weights)
            assert g["common_p95"]==finite(value)
            ages[k,arm]=(value,boots)
            for r in rows:
                routes["/".join((r["route"],k,arm))]={p:r[p] for p in ("programmed_ms","switch","first_red","positive","stop","last_safe","timely","false_frames","extra_cm","omit_extra_cm","exact_twin","pace","geometry","program_fallback","source_misses")}
        for ref,test in (("R8","F8"),("L","F8")):
            comp={nm:paired(data[nm,ref,k],data[nm,test,k]) for nm in names}
            state=lambda key:[v[key] for v in comp.values()]
            fields=dict(full=[v["common_psnr_gain_db"]["full_db"] for v in comp.values()],crop=[v["common_psnr_gain_db"]["crop_db"] for v in comp.values()],
                epe=[None if v is None else -v for v in state("common_epe_gain")],retention=[None if v is None else -v for v in state("retention_gain")])
            primary=ref=="R8";f=fraction if primary else .05
            vals={}
            for key,x in fields.items():
                obs,boot,supported=row_metric(x,weights)
                vals[key]=dict(observed=obs,lower=pct(boot,f) if len(boot) else None,upper=pct(boot,1-f) if len(boot) else None,
                    lower95=pct(boot,.05) if len(boot) else None,upper95=pct(boot,.95) if len(boot) else None,
                    supported_starts=supported,conditional_bootstrap_draws=len(boot))
            base_t,base_boot=ages[k,ref];test_t,test_boot=ages[k,test]
            # An unresolved (infinite minus infinite) timing contrast cannot pass.
            with np.errstate(invalid="ignore"):
                delta=test_boot-base_boot
            vals["age_loss"]=dict(observed=finite(test_t-base_t),upper=pct(delta,1-f) if np.isfinite(delta).all() else None,
                lower=pct(delta,f) if np.isfinite(delta).all() else None,upper95=pct(delta,.95) if np.isfinite(delta).all() else None)
            vals["absolute_age"]=dict(observed=finite(test_t),upper=pct(test_boot,1-f),upper95=pct(test_boot,.95))
            passed={}
            for key,limit in (("epe",d["margin_epe"]),("retention",d["margin_retention"]),("age_loss",d["margin_age_ms"]),("absolute_age",d["max_age_ms"])):
                upper=vals[key]["upper"];pass_=upper is not None and upper<=limit and vals[key].get("supported_starts",n)==n;passed[key]=pass_
            for key in ("full","crop"):passed[key]=vals[key]["lower"] is not None and vals[key]["lower"]>0
            secondary=dict(age_gain5=vals["age_loss"]["upper"] is not None and vals["age_loss"]["upper"]<=-5,
                 epe_gain_020=vals["epe"]["upper"] is not None and vals["epe"]["upper"]<=-.020 and vals["epe"]["supported_starts"]==n,
                 full_guard=vals["full"]["lower"] is not None and vals["full"]["lower"]>=-.10,
                 crop_guard=vals["crop"]["lower"] is not None and vals["crop"]["lower"]>=-.10,
                 retention_guard=passed["retention"],absolute_age=passed["absolute_age"])
            cs["/".join((k,ref,test))]=dict(states=comp,metrics=vals,primary_gates=passed if primary else None,
                practical_psnr={x:vals[x]["lower"] is not None and vals[x]["lower"]>=.5 for x in ("full","crop")},
                northstar_secondary=None if primary else secondary,
                common_3d=sum(v["endpoints"] for v in comp.values()),common_windows=sum(v["common_3d_windows"] for v in comp.values()),
                common_frames=sum(v["common_frames"] for v in comp.values()),forked=sum(v["fork_native_s"] is not None for v in comp.values()))
    allrows=list(data.values())
    counts=dict(routes=n,calibrations=len(d["calibration"]),streams=len(data),frames=sum(v["replayed_raw"] for v in allrows),
        subsamples=sum(v["subsamples"] for v in allrows),actors=sum(v["actor_count"] for v in allrows),
        acks=sum(sum(x is not None for x in v["common_age_ms"]) for v in allrows),pace=sum(v["pace"]["eligible"] for v in allrows),twins=sum(v["exact_twin"] for v in allrows),
        timely=sum(v["timely"] for v in allrows),false=sum(bool(v["false_frames"]) for v in allrows if v["kind"]=="go"))
    asserted={k:all(x["primary_gates"].values()) for k,x in cs.items() if x["primary_gates"] is not None}
    write(out/"results.json",dict(counts=counts,groups=allg,contrasts=cs,primary_pass=asserted,technical_pass=counts["pace"]==len(allrows),routes=routes,primary_bound_quantile=fraction))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scores",type=Path,default=ROOT/"scores");p.add_argument("--out",type=Path,default=ROOT);a=p.parse_args();main(a.scores,a.out)
