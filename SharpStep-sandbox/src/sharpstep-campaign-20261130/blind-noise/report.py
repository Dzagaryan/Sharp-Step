from pathlib import Path
from collections import defaultdict
import json
import numpy as np
HERE=Path(__file__).resolve().parent

def ci(rows):
    values=np.stack(rows)
    idx=np.random.default_rng(885127).integers(len(values),size=(12000,len(values)))
    return dict(mean=values.mean(0).tolist(),ci=np.quantile(values[idx].mean(1),[.025,.975],axis=0).T.tolist(),n=len(values))

def main():
    out={}
    photos={s["key"]:s["source"] for s in json.loads((HERE.parent/"natural-motion/design.json").read_text())["assignments"]}
    for scope,n in (("native",15),("photo",38)):
        paths=sorted((HERE/"scores"/scope).glob("*.json"));assert len(paths)==n
        output={}
        for l in ("50","200","1000"):
            group=defaultdict(list)
            for p in paths:
                rec=json.loads(p.read_text());vals=[]
                for row in rec["rows"].values():
                    d=row[l];tmp=[]
                    for label in ("known","blind","fixed_200"):
                        v=d["values"][label];tc=v["track"]["gaussian"]["all"]
                        tmp.extend([*v["rgb"]["db"],tc["epe"],tc["ret"]])
                    log=np.log2(np.array(d["white_e"])/d["true_e"])
                    tmp.extend([np.abs(log).mean(),log.mean()]);vals.append(tmp)
                group[photos[p.stem] if scope=="photo" else p.stem].append(np.mean(vals,0))
            v=np.stack([np.mean(q,0) for q in group.values()])
            output[l]=dict(blind_minus_known=ci((v[:,4:8]-v[:,:4])*[1,1,-1,1]),
                blind_minus_fixed200=ci((v[:,4:8]-v[:,8:12])*[1,1,-1,1]),
                absolute_error_stops=ci(v[:,12]),bias_stops=ci(v[:,13]))
        out[scope]=output
    cont=json.loads((HERE/"continuous.json").read_text())
    out["continuous"]={}
    for read in (3,6):
        sources=defaultdict(list)
        for r in cont:
            if r["read_e"]==read:
                sources[r["source"]].append(np.log2(r["pred"]/r["light"]))
        out["continuous"][read]=dict(median_absolute_stops=ci([np.median(np.abs(v)) for v in sources.values()]),
            median_bias_stops=ci([np.median(v) for v in sources.values()]))
    (HERE/"results.json").write_text(json.dumps(out,indent=1)+"\n")

if __name__=="__main__":
    main()
