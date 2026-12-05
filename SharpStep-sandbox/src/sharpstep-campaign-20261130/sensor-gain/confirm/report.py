"""One source is a mission. Re-select the strongest comparison in each bootstrap sample."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    des=json.loads((HERE.parents[1]/"cfa-camera-transfer/design.json").read_bytes())
    missions=[m for f in ("train","holdout") for m in sorted(des["folds"][f])]
    windows=[[json.loads(p.read_bytes()) for p in sorted((HERE/"scores"/m).glob("*.json"))] for m in missions]
    assert list(map(len,windows))==[9]*8
    rng=np.random.default_rng(535594)
    weights=np.concatenate([rng.multinomial(4,np.full(4,.25),24000) for _ in range(2)],axis=1)/8
    output={}
    for scenario in ("jumps","smooth"):
        rows={}
        for name in windows[0][0][scenario]:
            methods={}
            for method in ("compact","classic"):
                metrics=[]
                for site in windows:
                    arms=[w[scenario][name] for w in site]
                    q=np.array([[r[method] for r in a] for a in arms])
                    db=10*np.log10(255**2/q[:,:,0])
                    doses=np.array([[r["dose"] for r in a] for a in arms])
                    jump=np.abs(np.diff(np.log2(doses),axis=1))>1e-8
                    metrics.append(dict(db=db.mean(),pooled=10*np.log10(255**2/q[:,:,0].mean()),
                           dark=10*np.log10(255**2*q[:,:,2].sum()/q[:,:,1].sum()),
                           clip_pct=100*np.mean([r["clip"] for a in arms for r in a]),
                           after_change=db[:,1:][jump].mean(),
                           settled=float(db[:,1:][~jump].mean()) if np.any(~jump) else None))
                methods[method]={k:np.array([r[k] for r in metrics]) for k in metrics[0] if all(r[k] is not None for r in metrics)}
            rows[name]=methods
        group={}
        for method in ("compact","classic"):
            alternatives=["800","1600","2000","12800","headroom"]
            vals=lambda n,k:rows[n][method][k]
            best=max(alternatives,key=lambda a:vals(a,"db").mean())
            best_each_draw=np.max(np.stack([weights@vals(a,"db") for a in alternatives]),axis=0)
            joint=(weights@vals("two","db"))-best_each_draw
            def est(v):
                return {"mean":float(v.mean()),"ci":np.quantile(weights@v,[.025,.975]).tolist(),"positive":int((v>0).sum())}
            group[method]=dict(best=best,means={a:{k:float(v.mean()) for k,v in x[method].items()} for a,x in rows.items()},
                               two_vs_all=dict(mean=float((vals("two","db")-vals(best,"db")).mean()),ci=np.quantile(joint,[.025,.975]).tolist()),
                               two_vs_each={n:{k:est(vals("two",k)-vals(n,k)) for k in rows["two"][method]} for n in alternatives},
                               oracle_vs_two=est(vals("oracle","db")-vals("two","db")))
        output[scenario]=group
    result=dict(missions=8,windows=72,frames_per_scenario=864,groups=output)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
