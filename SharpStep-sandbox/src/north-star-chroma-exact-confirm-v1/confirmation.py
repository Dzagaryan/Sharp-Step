"""Paired route bootstrap of optical gains and actual 50 Hz motor-age noninferiority."""
from pathlib import Path
from math import ceil
import argparse
import importlib.util
import json
import numpy as np
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"north-star-acquisition-confirm-audit-v1/statistics.py"
spec=importlib.util.spec_from_file_location("registered_cluster_method",SOURCE)
sp=importlib.util.module_from_spec(spec);spec.loader.exec_module(sp)
def read(p):return json.loads(p.read_text())
def ci(k,n):
    return [float(beta.ppf(.025,k,n+1-k)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]
def finite(value):
    return float(value) if np.isfinite(value) else None
def q(a,v):return float(np.quantile(a,v,method="inverted_cdf"))
def stat(point,samples,direction,alpha,threshold,strict=False):
    tail=alpha if direction=="lower" else 1-alpha
    bound=q(samples,tail)
    passes=(bound>threshold if strict else bound>=threshold) if direction=="lower" else bound<=threshold
    return dict(estimate=finite(point),ci95=[finite(q(samples,.025)),finite(q(samples,.975))],one_sided=direction,
                simultaneous_bound=finite(bound),threshold=threshold,passes=bool(passes))
def percent(vals):return q(vals,.95)
def common(r,alt):
    if r["hashes"]==alt["hashes"]:fork=None
    else:
        ticks=[s["stop"]["tick"] for s in (r,alt) if s["stop"]]
        assert ticks and (r["stop"] or {}).get("tick")!=(alt["stop"] or {}).get("tick")
        fork=min(ticks)/50
    ids=[i for i in range(102) if fork is None or (i+.5)/30-.006+.004<fork-1e-9]
    for i in ids:
        assert r["detector"][i]["raw_y"]==r["detector"][i]["output_y"]==alt["detector"][i]["output_y"]==alt["detector"][i]["raw_y"]
    checks=[]
    for a,b in zip(r["video"]["windows"],alt["video"]["windows"],strict=True):
        if a["first"]+11 not in ids:continue
        assert a["reference_sha"]==b["reference_sha"] and a["eligible"]==b["eligible"]
        for k in ("epe","retention"):assert a["scores"]["available"][k]==b["scores"]["available"][k]
        checks.append(dict(first=a["first"],count=a["eligible"],tail=a["tail"]))
    shared={}
    for k in ("full_db","crop_db"):
        u=r["video"]["quality_by_frame"]["available"][k];v=alt["video"]["quality_by_frame"]["available"][k]
        shared[k]=float(np.mean([v[i]-u[i] for i in ids]))
    lo,hi=(r["stop"] or {}).get("tick"),(alt["stop"] or {}).get("tick")
    mask=lambda s:sum(s["detector"][i]["delivered"]["decision"]=="stop" for i in ids)
    return dict(shared_frames=len(ids),equal_gray_bytes=len(ids)*216*384,identical_3d_windows=checks,
        shared_psnr_gain_db=shared,first_different_body_command_s=fork,brake_ticks=[lo,hi],
        different_detector_decisions=sum(r["detector"][i]["delivered"]["decision"]!=alt["detector"][i]["delivered"]["decision"] for i in ids))
def run(out):
    d=read(HERE/"design.json");res=read(out/"results.json");doses=read(out/"doses.json")
    n=len(d["assignments"]);assert n==12
    rng=np.random.default_rng(d["bootstrap_seed"]);draw=rng.integers(n,size=(d["bootstrap_n"],n))
    counts=np.stack([(draw==i).sum(axis=1) for i in range(n)],axis=1).astype("i2")
    alpha=d["alpha"]/d["directed_tests"]
    results={};routes={};gate={};qmarks=[]
    for kind in ("stop","go"):
        ref=[];candidate=[];pairs=[]
        for name,branch in d["assignments"]:
            r,c=[read(out/"scores"/f"{name}-{branch}-{arm}-{kind}.json") for arm in d["arms"]]
            ref.append(r);candidate.append(c);s=common(r,c);pairs.append(s)
            arr=np.asarray([[np.inf if v is None else v for v in o["common_age_ms"]] for o in (r,c)])
            s["motor_p95_ms"]=[finite(percent(a)) for a in arr]
            s["motor_p95_loss_ms"]=finite(percent(arr[1])-percent(arr[0]))
            s["ticks_moved"]={key:sum(condition(a,b) for a,b in zip(r["perceived_slots"],c["perceived_slots"],strict=True))
                for key,condition in (("earlier",lambda a,b:a is not None and b is not None and b<a),("later",lambda a,b:a is not None and b is not None and b>a),
                   ("same",lambda a,b:a is not None and b==a),("unpaired",lambda a,b:a is None or b is None))}
            s["psnr_gain_db"]={}
            for metric in ("full_db","crop_db"):
                qrgb=lambda row,source:np.mean(row["video"]["quality_by_frame"][source][metric])
                s["psnr_gain_db"][metric]=float(qrgb(c,"available")-qrgb(r,"available"))
                s.setdefault("own_gain_db",{})[metric]=float(qrgb(c,"available")-qrgb(c,"raw"))
            if name not in routes:routes[name]={}
            routes[name][kind]=s
        ages=[np.asarray([[np.inf if v is None else v for v in row["common_age_ms"]] for row in values]) for values in (ref,candidate)]
        boots=[sp.cluster_q(v,counts) for v in ages]
        # Independent direct order statistic checks every bootstrap draw, including identical values.
        for v,b in zip(ages,boots,strict=True):
            rank=ceil(.95*v.size)-1
            for i in range(0,len(draw),256):
                direct_rows=v[draw[i:i+256]].reshape(-1,v.size)
                np.testing.assert_array_equal(np.partition(direct_rows,rank,axis=1)[:,rank],b[i:i+256])
        m={}
        for metric in ("full_db","crop_db"):
            v=np.array([s["psnr_gain_db"][metric] for s in pairs])
            m[metric]=stat(v.mean(),v[draw].mean(axis=1),"lower",alpha,0.,True)
            m[metric]["target_db"]=d["quality_target_db"];m[metric]["target_pass"]=m[metric]["simultaneous_bound"]>=d["quality_target_db"]
            m[metric]["improved_routes"]=int((v>0).sum())
            m[metric]["mean_gain_own_raw"]=float(np.mean([s["own_gain_db"][metric] for s in pairs]))
            m[metric]["mean_gain_common_scene"]=float(np.mean([s["shared_psnr_gain_db"][metric] for s in pairs]))
            qmarks.append(m[metric]["target_pass"])
        loss=boots[1]-boots[0]
        # Every missing ACK separately fails the pace gate. If a resample yields two
        # infinite tails it cannot establish noninferiority for that draw.
        loss=np.where(np.isnan(loss),np.inf,loss)
        direct=percent(ages[1].flatten())-percent(ages[0].flatten());direct=np.inf if np.isnan(direct) else direct
        m["motor_p95_loss_ms"]=stat(direct,loss,"upper",alpha,d["max_age_loss_ms"])
        m["motor_p95_candidate_ms"]=stat(percent(ages[1].flatten()),boots[1],"upper",alpha,d["max_age_ms"])
        m["motor_p95_raw_ms"]=finite(percent(ages[0].flatten()))
        results[kind]=m
        for arm,values in zip(d["arms"],(ref,candidate),strict=True):
            physical=sum((v["timely"] if kind=="stop" else (v["stop"] is None and v["exact_twin"] and not v["false_frames"])) for v in values)
            passed=sum(v["pace"]["eligible"] for v in values)
            valid=sum(v["geometry"]["valid"] for v in values)
            clear=sum(not bool(v["false_frames"]) for v in values)
            gate[arm+"/"+kind]=dict(physical=int(physical),physical_ci95=ci(physical,n),pace=int(passed),pace_ci95=ci(passed,n),
                no_false_stop=int(clear),no_false_ci95=ci(clear,n),geometry=int(valid),total=n,
                pace_exceptions=[{"route":v["route"],"checks":v["pace"]["checks"],"debt_p95_ms":v["pace"]["debt_p95_ms"],"terminal_ms":v["pace"]["terminal_debt_ms"]} for v in values if not v["pace"]["eligible"]],
                outcome_exceptions=[v["route"] for v in values if (kind=="stop" and not v["timely"]) or v["false_frames"] or (kind=="go" and (v["stop"] or not v["exact_twin"]))])
    statistical=all(metric["passes"] for m in results.values() for k,metric in m.items() if k!="motor_p95_raw_ms")
    operational=all(min(v[k] for k in ("physical","pace","geometry","no_false_stop"))==n for v in gate.values())
    geometrical=all(r["geometry"]["valid"] for cal in doses.values() for r in cal)
    assert res["counts"]["frames"]==4896 and res["counts"]["post"]==4896
    x=dict(candidate_gray_frames=n*2*102,candidate_gray_bytes=n*2*102*216*384,
           candidate_replayed_rgb_bytes=n*2*102*216*384*3,all_replayed_raw=res["counts"]["raw"],
           routes_with_common_track_support={kind:sum(any(w["count"] for w in routes[k][kind]["identical_3d_windows"] if not w["tail"]) for k in routes) for kind in ("stop","go")})
    result=dict(sample_unit="independent Go2 start",n=n,bootstrap=len(draw),one_sided_error_per_claim=alpha,
        inference=results,operational=gate,route=routes,identity=x,passes=dict(statistical=statistical,
        quality_target=all(qmarks),operational=operational,dose_geometry=geometrical,
        engineering=statistical and operational and geometrical))
    (out/"confirmation.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE);run(p.parse_args().out)
