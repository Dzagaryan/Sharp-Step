"""Execute one preassigned cohort-level decision without opening an incomplete set."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm,t

HERE=Path(__file__).resolve().parent
LEVEL={90:.0025,300:.005,810:.0175}
NEXT={90:300,300:810,810:None}
THRESHOLDS={"candidate-deepgyro":-.10,"candidate-first_blind":.20}
ARMS=("candidate","rgb","deepgyro","first_blind","photon")


def estimate(x,alpha):
    x=np.asarray(x)
    n=len(x)
    mean=float(x.mean())
    sd=float(x.std(ddof=1))
    size=t.ppf(1-alpha,n-1)*sd/np.sqrt(n)
    return dict(mean=mean,sd=sd,adjusted_interval=[mean-size,mean+size],positive=int((x>0).sum()))


def conditional_power(mean,sd,n,threshold,total=810):
    if n>=total or sd==0:
        return float(mean>threshold)
    remainder=total-n
    future_needed=(total*threshold+norm.ppf(1-LEVEL[810])*sd*np.sqrt(total)-n*mean)/remainder
    return float(norm.sf((future_needed-mean)*np.sqrt(remainder)/sd))


def decide(groups,coverage,speed_ratio,limit):
    passed=all(v[k]["psnr"]["adjusted_interval"][0]>theta for v in groups.values() for k,theta in THRESHOLDS.items())
    if passed and coverage>=.95 and speed_ratio>=3:
        return "success",None
    if limit==810:
        return "finished_without_joint_acceptance",None
    for k,theta in THRESHOLDS.items():
        if all(v[k]["psnr"]["adjusted_interval"][1]<theta or v[k]["conditional_power"]<.1 for v in groups.values()):
            return "futility",None
    return "continue",NEXT[limit]


def load_json(p):
    return json.loads(p.read_text())


def main(limit):
    assert limit in LEVEL
    if limit!=90:
        prev=load_json(HERE/f"look-{90 if limit==300 else 300}.json")
        assert prev["decision"]=="continue" and prev["next"]==limit
    specs=load_json(HERE/"design.json")["clips"][:limit]
    outcomes={c["clip_id"]:load_json(HERE/"outcomes"/(c["clip_id"]+".json")) for c in specs}
    needed=[k for k,v in outcomes.items() if v["eligible_frames"]]
    # No interim examination of quality if a single required recording or control is missing.
    assert all((HERE/"scores"/(k+".json")).is_file() for k in needed)
    cpu=load_json(HERE/"cpu.json")
    ratio=cpu["deepgyro_p50_ms"]/cpu["candidate_p50_ms"]
    routes={}
    counts={}
    for k in needed:
        frames=load_json(HERE/"scores"/(k+".json"))
        assert [r["frame"] for r in frames]==outcomes[k]["eligible_frames"]
        counts[k]=len(frames)
        routes[k]={}
        for m in ARMS:
            samples=[r["methods"][m] for r in frames]
            metrics={q:float(np.mean([v[q] for v in samples])) for q in ("psnr","crop8","ssim","mse")}
            assert all(np.isfinite(v) for v in metrics.values()) and metrics["mse"]>0
            for obs in samples:
                assert abs(10*np.log10(255**2/obs["mse"])-obs["psnr"])<1e-7
            metrics["pooled_psnr"]=float(10*np.log10(255**2/metrics["mse"]))
            routes[k][m]=metrics
    complete=[k for k in needed if outcomes[k]["status"]=="complete"]
    assert all(counts[k]==10 for k in complete)
    comparisons={}
    pairs=[("candidate",b) for b in ARMS[1:]]+[("rgb","deepgyro"),("rgb","first_blind")]
    for name,keys in (("observed",needed),("complete",complete)):
        vals={}
        for a,b in pairs:
            pair=a+"-"+b
            vals[pair]={q:estimate([routes[k][a][q]-routes[k][b][q] for k in keys],LEVEL[limit])
                        for q in ("psnr","crop8","ssim","pooled_psnr")}
            if pair in THRESHOLDS:
                p=vals[pair]["psnr"]
                vals[pair]["conditional_power"]=conditional_power(p["mean"],p["sd"],len(keys),THRESHOLDS[pair])
        comparisons[name]=vals
    n_frames=sum(counts.values())
    cover=n_frames/(10*limit)
    decision,next_look=decide(comparisons,cover,ratio,limit)
    missing={}
    if n_frames<10*limit:
        for pair,theta in THRESHOLDS.items():
            a,b=pair.split("-")
            total=sum(counts[k]*(routes[k][a]["psnr"]-routes[k][b]["psnr"]) for k in needed)
            missing[pair]=(10*limit*theta-total)/(10*limit-n_frames)
    strata={}
    for field in ("profile","surface"):
        strata[field]={}
        for category in sorted({c[field] for c in specs}):
            keys=[c["clip_id"] for c in specs if c[field]==category and c["clip_id"] in routes]
            strata[field][category]={b:np.mean([routes[k]["candidate"]["psnr"]-routes[k][b]["psnr"] for k in keys]) for b in ARMS[1:]}
    report=dict(assigned=limit,complete=len(complete),observed=len(needed),n_frames=n_frames,coverage=cover,
                alpha_one_sided=LEVEL[limit],speed_ratio=ratio,cpu=cpu,decision=decision,next=next_look,
                comparisons=comparisons,needed_psnr_on_missing_frames=missing,by_stratum=strata,
                status_by_clip={k:v["status"] for k,v in outcomes.items()},routes=routes)
    path=HERE/f"look-{limit}.json"
    content=json.dumps(report,indent=1,allow_nan=False)+"\n"
    if path.exists() and path.read_text()!=content:
        raise RuntimeError("Previously opened decision differs from recomputation")
    path.write_text(content)
    print(decision,next_look,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
