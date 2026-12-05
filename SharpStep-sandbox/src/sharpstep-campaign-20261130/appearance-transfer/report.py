"""Equal weight per independent texture, with separate geometric and optical coverage."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
def contrast(candidate,refs,idx,sign):
    a=np.stack([sign*(candidate-v) for v in refs.values()],axis=1)
    blocks=[a[i].mean(1).min(1) for i in np.array_split(idx,60)]
    return dict(gain=a.mean(0).min(0).tolist(),
        ci=np.quantile(np.concatenate(blocks),[.025,.975],axis=0).T.tolist())

def main():
    d=json.loads((HERE/"design.json").read_text())
    meta={s["name"]:s for s in d["sources"]}
    raw=[json.loads((HERE/"scores"/(r["key"]+".json")).read_text()) for r in d["assignments"] if r["split"]=="test"]
    result={}
    for group in ("material","robot_photo","Fabric","Tiles"):
        rows=[r for r in raw if meta[r["source"]]["kind"]==group or r["source"].startswith(group)]
        if not rows:
            continue
        summary=dict(windows=len(rows),sources=len(set(r["source"] for r in rows)),anchors=sum(r["n"] for r in rows),
            corners_outside=sum(r["outside"] for r in rows),empty=[r["id"] for r in rows if not r["n"]],scores={})
        for l,head in ((50,"video"),(200,"motion"),(1000,"motion")):
            levels={}
            for task in ("rgb","track"):
                collections=defaultdict(lambda:defaultdict(list))
                for row in rows:
                    if task=="track" and not row["n"]:
                        continue
                    for method,v in row["methods"][str(l)].items():
                        if task=="rgb":
                            collections[method][row["source"]].append(v["rgb"]["db"]+v["rgb"]["mse"])
                        else:
                            for tr,meas in v["track"].items():
                                collections[method+"-"+tr][row["source"]].append([meas["all"]["epe"],meas["all"]["ret"]])
                if not collections:
                    continue
                src=sorted(next(iter(collections.values())))
                tbl={k:np.stack([np.mean(g[s],axis=0) for s in src]) for k,g in collections.items()}
                means={k:v.mean(0).tolist() for k,v in tbl.items()}
                if task=="rgb":
                    tbl={k:v[:,:2] for k,v in tbl.items()}
                sign=np.array([1,1] if task=="rgb" else [-1,1])
                idx=np.random.default_rng(721103).integers(len(src),size=(12000,len(src)))
                suffix="" if task=="rgb" else "-standard"
                selected="mixed_"+head+suffix
                classics={k:v for k,v in tbl.items() if not k.startswith(("mixed_","original_"))}
                diffs={}
                for label,left,right in [
                    ("selected_vs_classical",selected,classics),
                    ("original_vs_classical","original_"+head+suffix,classics),
                    ("training_mix",selected,{"original":tbl["original_"+head+suffix]}),
                    ("history","mixed_video"+suffix,{"spatial":tbl["mixed_rgb"+suffix]}),
                    ("gyro","mixed_motion"+suffix,{"video":tbl["mixed_video"+suffix]}),
                    ("task_loss","mixed_task"+suffix,{"motion":tbl["mixed_motion"+suffix]})]:
                    diffs[label]=contrast(tbl[left],right,idx,sign)
                levels[task]=dict(sources=src,means=means,comparisons=diffs)
            summary["scores"][l]=levels
        result[group]=summary
    (HERE/"results.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
