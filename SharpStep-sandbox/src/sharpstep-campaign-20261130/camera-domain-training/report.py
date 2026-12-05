from pathlib import Path
import json
import time
import numpy as np
HERE=Path(__file__).resolve().parent
fields=["full_db","crop8_db","pose_deg","fallback_deg","visual_valid_pct","tile_rmse_p90","dark_pooled_db","bright_pooled_db"]
def diff(arr,base,ids,sign):
    v=np.stack([(arr-x)*sign for x in base],axis=1)
    q=np.vstack([v[i].mean(1).min(1) for i in np.array_split(ids,60)])
    return dict(mean=v.mean(0).min(0).tolist(),ci=np.quantile(q,[.025,.975],axis=0).T.tolist())
def main():
    while len(list((HERE/"scores").glob("*/*.json")))<88 or len(list((HERE/"native").glob("*/*.json")))<24:
        time.sleep(2)
    rows=[json.loads(p.read_text()) for p in (HERE/"scores").glob("*/*.json")]
    tags=sorted({r["mission"] for r in rows})
    groups={};rng=np.random.default_rng(108743);folds=json.loads((HERE/"folds.json").read_text())
    ids=np.column_stack([rng.choice([tags.index(t) for t in sort],size=(12000,4)) for sort in (folds["train"],folds["holdout"])])
    nat=[json.loads(p.read_text()) for p in (HERE/"native").glob("*/*.json")];rids=sorted(set(r["route"] for r in nat))
    for l in ("50","200","1000"):
        arr={};source={}
        for m in rows[0]["results"][l]:
            a=[]
            for tag in tags:
                one=[v["results"][l][m] for v in rows if v["mission"]==tag]
                assert len(one)==11
                sums=np.mean([[*r["quality"]["rgb"]["db"],r["pose"]["error"],r["pose"]["fallback"],100.*r["pose"]["valid"],r["quality"]["tile_rmse_p90"]] for r in one],0)
                region=[]
                for name in ("dark","bright"):
                    count=sum(z["quality"][name+"_n"] for z in one)
                    total=sum(z["quality"][name+"_sse"] for z in one)
                    region.append(10*np.log10(255**2/(total/(3*count))))
                a.append(np.r_[sums,region])
            arr[m]=np.stack(a)
        sign=np.array([1,1,-1,-1,1,-1,1,1])
        contrasts={}
        for m in ("trained","noise2noise","extra"):
            refs={"initial":["prior"],"all_feasible":["prior","extra","photon","classic","bm","bm4","mixed","adaptive","raw"],
                "classical":["classic","bm","bm4","raw","photon"],"more_native":["extra"],"noise_target":["noise2noise"]}
            contrasts[m]={k:diff(arr[m],[arr[n] for n in group],ids,sign) for k,group in refs.items()}
        for name in nat[0]["results"][l]:
            source[name]=np.stack([np.mean([[*r["results"][l][name]["rgb"]["db"],r["results"][l][name]["track"]["standard"]["all"]["epe"],
                r["results"][l][name]["track"]["standard"]["all"]["ret"]] for r in nat if r["route"]==key],axis=0) for key in rids])
        boot=rng.integers(len(rids),size=(12000,len(rids)))
        groups[l]=dict(by_mission={m:v.tolist() for m,v in arr.items()},means={m:v.mean(0).tolist() for m,v in arr.items()},
            comparisons=contrasts,procedural_means={m:a.mean(0).tolist() for m,a in source.items()},
            procedural_vs_initial={m:diff(a,[source["prior"]],boot,np.array([1,1,-1,1])) for m,a in source.items() if m!="prior"})
    dest=dict(tags=tags,folds=folds,windows=len(rows),frames=len(rows)*12,native_routes=rids,columns=fields,groups=groups)
    (HERE/"results.json").write_text(json.dumps(dest,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
