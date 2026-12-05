import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
def read(stage):
    return [json.loads(p.read_text()) for p in sorted((HERE/stage).glob("*.json"))]
def choose():
    rows=read("dev");assert len(rows)==6
    settings={}
    for l,arms in rows[0]["results"].items():
        settings[l]={}
        for a,val in arms.items():
            settings[l][a]=min(val["errors"],key=lambda k:np.mean([r["results"][l][a]["errors"][k] for r in rows]))
    (HERE/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
def summarize(stage):
    data=read(stage);assert len(data)==(6 if stage=="dev" else 18)
    choice=json.loads((HERE/"settings.json").read_text())
    res={}
    idx=np.random.default_rng(35854).integers(len(data),size=(12000,len(data)))
    for l,arms in choice.items():
        by={}
        for arm,key in arms.items():
            rs=[r["results"][l][arm] for r in data]
            by[arm]=np.stack([[np.mean(v["errors"][key]),np.mean(v["errors"]["0.0/90/36/25"]),v["miss"][key]/r["n"],*v["rgb"]["db"]] for v,r in zip(rs,data)])
        delta={k:(by["fast_video"]-v)*np.array([-1,-1,-1,1,1]) for k,v in by.items() if k!="fast_video"}
        summary=lambda v:dict(mean=v.mean(0).tolist(),ci=np.quantile(v[idx].mean(1),[.025,.975],axis=0).tolist())
        stack=np.stack(list(delta.values()),axis=2)
        res[l]=dict(means={k:v.mean(0).tolist() for k,v in by.items()},gains={k:summary(v) for k,v in delta.items()},
            hardest=dict(mean=stack.mean(0).min(1).tolist(),ci=np.quantile(stack[idx].mean(1).min(2),[.025,.975],axis=0).tolist()))
    dest=dict(worlds=len(data),frames=sum(r["n"] for r in data),gt_reproduction_max_mae=max(max(r["rgb_reproduction_mae"]) for r in data),
        columns=["tuned_capped_x_error_px192","stock_capped_x_error_px192","tuned_missing_fraction","full_db","crop8_db"],settings=choice,groups=res)
    (HERE/(stage+"-results.json")).write_text(json.dumps(dest,indent=1)+"\n")
if __name__=="__main__":
    if sys.argv[1]=="dev":
        choose()
    summarize(sys.argv[1])
