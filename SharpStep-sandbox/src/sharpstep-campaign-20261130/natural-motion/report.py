from pathlib import Path
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"temporal-network"))
from select_models import compare,describe

def main(inside=False):
    design=json.loads((HERE/"design.json").read_text());meta={s["name"]:s for s in design["sources"]}
    data=[json.loads((HERE/"scores"/(s["key"]+".json")).read_text()) for s in design["assignments"]]
    if inside:
        data=[row for row in data if row["outside"]==0]
    sources=sorted({v["source"] for v in data})
    result=dict(sources=len(sources),windows=len(data),points=sum(v["n"] for v in data),
        no_features=[v["id"] for v in data if not v["n"]],outside=sum(v["outside"] for v in data),
        quad_mean=np.mean([v["quadrature"] for v in data],axis=0).tolist(),
        quad_max=np.max([v["quadrature"] for v in data],axis=0).tolist(),metrics={})
    assert all(v["n"] for v in data),"Report optical and track coverage separately for empty texture"
    for l,chosen in ((50,"video"),(200,"motion"),(1000,"motion")):
        bank={}
        for m in data[0]["metrics"][str(l)]:
            for tr in ("standard","gaussian"):
                values=[]
                for src in sources:
                    group=[]
                    for v in data:
                        if v["source"]!=src:
                            continue
                        rec=v["metrics"][str(l)][m]
                        t=rec["track"][tr]["all"]
                        group.append([*rec["rgb"]["db"],t["epe"],t["ret"],*rec["rgb"]["mse"]])
                    values.append(np.mean(group,axis=0))
                bank[m+"-"+tr]=np.stack(values)
        learned={"rgb","video","motion","task"}
        classes={k:x for k,x in bank.items() if k.split("-")[0] not in learned}
        result["metrics"][l]=dict(values={m:describe(v) for m,v in bank.items()},groups={})
        field=result["metrics"][l]["groups"]
        for group in ("all","photo","hdr1k","hdr4k"):
            mask=np.array([group=="all" or meta[k]["kind"]==group for k in sources])
            if not mask.any():
                continue
            contender=bank[chosen+"-standard"][mask]
            refs={k:v[mask] for k,v in classes.items()}
            field[group]=dict(sources=int(mask.sum()),winner=chosen,vs_classical=compare(contender,refs),
                vs_spatial=compare(contender,{"rgb":bank["rgb-standard"][mask]}),
                motion_vs_video=compare(bank["motion-standard"][mask],{"video":bank["video-standard"][mask]}),
                task_vs_motion=compare(bank["task-standard"][mask],{"motion":bank["motion-standard"][mask]}))
    path=HERE/("interior-only.json" if inside else "results.json")
    path.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    main("--inside" in sys.argv)
