"""Compare the registered geometry and weight controls on equal motion states."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
OTHER=HERE.parent/"north-star-original-gs20-restorers-v1"
Q=1.9910740651307515
TARGET="C/five-near/near"
def read(p):return json.loads(p.read_text())
def ci(seq):
    a=np.array([v for v in seq if v is not None],dtype=float)
    n=len(a)
    if not n:return dict(n=0,mean=None,ci95=None)
    mid=float(a.mean())
    s=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n) if n>1 else None
    return dict(n=n,mean=mid,ci95=[mid-s,mid+s] if s is not None else None)
def avg(v):return float(np.mean(v)) if v else None
def study(root):
    data={}
    modes=set()
    for p in sorted((root/"scores").glob("*.json")):
        src=read(p)
        fast=read(OTHER/"scores"/"fast"/p.name)
        extras=["raw","Fast0","FastG","FastS","FastC"]
        full=dict(src["photos"])
        for m in extras:full[m]=[[v["full"],v["crop"]] for v in fast["photos"][m]]
        modes.update(full)
        for w,v in zip(src["windows"],fast["windows"],strict=True):
            for m in extras:w["scores"][m]=v["scores"][m]
        for group in ("all","high","low"):
            picks=[w for w in src["windows"] if group=="all" or ((w["ray"]>=Q)==(group=="high"))]
            keep=[w for w in picks if w["support"]]
            idx=list(range(150)) if group=="all" else [i for w in picks for i in range(w["first"],w["first"]+12)]
            by={}
            for m,photos in full.items():
                by[m]=dict(epe=avg([w["scores"][m]["epe"] for w in keep]),retention=avg([w["scores"][m]["retention"] for w in keep]),
                           full=avg([photos[i][0] for i in idx if photos[i][0] is not None]),crop=avg([photos[i][1] for i in idx if photos[i][1] is not None]))
            tag=src["split"]+"/"+group
            data.setdefault(tag,{})[src["clip"]]=dict(values=by,assigned=len(picks),eligible=len(keep),points=sum(w["support"] for w in keep))
    scenarios={}
    for tag,clips in data.items():
        assert len(clips)==10
        means={m:{f:ci([x["values"][m][f] for x in clips.values()]) for f in ("epe","retention","full","crop")} for m in sorted(modes)}
        controls=["raw","Fast0","FastG","FastS",*[m for m in sorted(modes) if m.startswith("S/")]]
        winner=min(controls,key=lambda m:means[m]["epe"]["mean"])
        pairs=[(a,TARGET) for a in [*controls,"C/five-near/all","C/five-near/old","C/two-near/near","C/five-far/near","C/two-far/old","FastC"]]
        for m in ("S","C"):
            for geometry in ("two-far","two-near","five-far","five-near"):
                for base in ("old","all"):pairs.append((f"{m}/{geometry}/{base}",f"{m}/{geometry}/near"))
            for a,b in (("two-near","five-near"),("two-far","five-far"),("two-far","two-near"),("five-far","five-near")):
                pairs.append((f"{m}/{a}/old",f"{m}/{b}/old"))
        contrasts={}
        for a,b in pairs:
            contrasts[a+" → "+b]={f:ci([(1 if f=="epe" else -1)*(v["values"][a][f]-v["values"][b][f]) for v in clips.values() if v["values"][a][f] is not None and v["values"][b][f] is not None]) for f in ("epe","retention","full","crop")}
        scenarios[tag]=dict(cases=clips,means=means,contrasts=contrasts,lowest_epe_sensor=winner,
                            assigned=sum(x["assigned"] for x in clips.values()),eligible=sum(x["eligible"] for x in clips.values()),points=sum(x["points"] for x in clips.values()))
    assert len(scenarios)==6
    return dict(target=TARGET,threshold=Q,scenarios=scenarios)
if __name__=="__main__":
    import sys
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    (root/"results.json").write_text(json.dumps(study(root),indent=1,ensure_ascii=False,allow_nan=False)+"\n")
