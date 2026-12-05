from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def interval(values,weights):
    a=np.asarray(values,dtype="f8")
    return dict(mean=float(a.mean()),ci=np.quantile(weights@a,[.025,.975]).tolist(),positive_sites=int((a>0).sum()))


def main():
    des=json.loads((HERE.parent/"cfa-camera-transfer/design.json").read_text())
    missions=[m for f in ("train","holdout") for m in sorted(des["folds"][f])]
    windows=[[json.loads((HERE/"scores-all-sites"/m/f"{s}.json").read_bytes()) for s in des["test"]] for m in missions]
    rng=np.random.default_rng(535594)
    weights=np.concatenate([rng.multinomial(4,np.full(4,.25),24000) for _ in range(2)],axis=1)/8
    groups={}
    for scenario in ("dark","changing"):
        by_method={}
        modes=list(windows[0][0][scenario])
        for method in ("compact","classic"):
            store={}
            for arm in modes:
                stats=[]
                for site in windows:
                    frames=[f for w in site for f in w[scenario][arm]]
                    a=np.array([f[method] for f in frames])
                    db=10*np.log10(255**2/a[:,0])
                    dose=np.array([f["dose"] for f in frames])
                    m=dict(db=float(db.mean()),pooled=float(10*np.log10(255**2/a[:,0].mean())),
                           dark=float(10*np.log10(255**2*a[:,2].sum()/a[:,1].sum())),clip_pct=100*np.mean([f["clip"] for f in frames]),
                           first=float(db[::12].mean()) if scenario=="dark" else float(db.reshape(-1,12)[:,[3,6,9]].mean()),
                           settled=float(db.reshape(-1,12)[:,1:].mean()) if scenario=="dark" else float(db.reshape(-1,3)[:,1:].mean()))
                    m.update({f"dose_{q}":float(db[dose==q].mean()) for q in np.unique(dose)})
                    stats.append(m)
                store[arm]={k:np.array([m[k] for m in stats]) for k in stats[0]}
            pairs=[("2000","1600"),("12800","2000"),("2000","800"),("truth_2000","2000")]
            best=max([str(iso) for iso in (800,1600,2000,12800)],key=lambda k:np.mean(store[k]["db"]))
            if scenario=="changing":
                pairs.extend([("headroom",best),("read_opt","headroom"),("headroom","cycle")])
            by_method[method]={"best_fixed":best,"means":{m:{k:float(v.mean()) for k,v in row.items()} for m,row in store.items()},
                               "paired":{m+"_vs_"+p:{key:interval(store[m][key]-store[p][key],weights) for key in store[m]} for m,p in pairs}}
        groups[scenario]=by_method
    both=lambda x: (x["headroom"],x["read_opt"])
    equal=sum([a["iso"] for a in aa]==[b["iso"] for b in bb] for site in windows for w in site for aa,bb in [both(w["changing"])])
    profiles=json.loads((HERE/"calibrations.json").read_bytes())
    profile_stats={}
    for iso,item in profiles.items():
        ref=item["truth"]
        profile_stats[iso]={k:np.percentile([abs(r[k]/ref[k]-1)*100 for r in item["replicates"]],[50,95,100]).tolist()
                            for k in ("gain_dn_per_e","read_e")}
    result=dict(missions=missions,windows=sum(map(len,windows)),frames_per_scenario=sum(map(len,windows))*12,
                equal_dynamic_schedules=equal,profile_absolute_percent_errors=profile_stats,groups=groups)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
