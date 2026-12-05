from collections import defaultdict
from pathlib import Path
import json
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"temporal-network"))
from select_models import table
def group(rows,src,l,foreign=False):
    by=defaultdict(list)
    for r in rows:
        layer=r["levels"][l]["methods"] if foreign else r["methods"][l]
        for name,val in layer.items():
            tracks=val.get("track")
            tr=tracks["standard"]["all"] if tracks else {}
            by[(name,r["source"])].append([*val["rgb"]["db"],tr.get("epe",0),tr.get("ret",0),*val["rgb"]["mse"]])
    return {k:np.stack([np.mean(by[k,s],axis=0) for s in src]) for k,_ in by}
def comp(x,base,geometry):
    width=4 if geometry else 2
    delta=np.stack([(x[:,:width]-v[:,:width])*np.array([1,1,-1,1])[:width] for v in base.values()],1)
    rng=np.random.default_rng(128761);idx=rng.integers(len(x),size=(12000,len(x)))
    dist=np.concatenate([delta[chunk].mean(1).min(1) for chunk in np.array_split(idx,120)])
    return dict(mean=delta.mean(0).min(0).tolist(),ci=np.quantile(dist,[.025,.975],axis=0).T.tolist())
def main():
    report={}
    for domain,total in (("native",120),("objects",34),("robot",32)):
        folder=HERE/"scores"/domain
        while len(list(folder.glob("*.json")))<total:
            time.sleep(2)
        rows=[json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
        src=sorted({r["source"] for r in rows});geo=domain!="robot"
        section=dict(windows=total,sources=src,anchors=sum(r["n"] for r in rows),lights={})
        for l,ms in (("50",20),("200",12),("1000",8)):
            ours=group(rows,src,l)
            if domain=="native":
                base=BASE/"fast-confirm"
                ids,classic=table(base/"development/confirmation",int(l));keys,small=table(base/"evaluation",int(l))
                keys30,bm=table(base/"external/confirmation",int(l))
                assert keys==ids==src and keys30==src[:30]
                parents=dict(original=ours["original"],mixed=ours["mixed"],compact=small[f"{ms}-video-standard"])
                refs={"all_classical":classic,"compact":{k:parents[k] for k in ("compact",)},"project_heads":parents}
            else:
                foreign=[json.loads((BASE/"adaptive-restoration/scores"/domain/(r["id"]+".json")).read_text()) for r in rows]
                assert all(a["source"]==b["source"] and a["n"]==b["n"] for a,b in zip(rows,foreign))
                parents=group(foreign,src,l,True)
                refs=dict(classical={k:parents[k] for k in ("classic","bm","bm4")},learned={k:parents[k] for k in ("old","mixed")},
                    adaptive={"adaptive":parents["adaptive"]},all_feasible={k:v for k,v in parents.items() if k!="oracle"})
            comparisons={}
            for name in ("causal","centered"):
                x=ours[name];bench={k:comp(x,arms,geo) for k,arms in refs.items()}
                if domain=="native":
                    bench["bm3d_and_classical_first30"]=comp(x[:30],bm|{k:v[:30] for k,v in classic.items()},True)
                bench["vs_other_five_frame"]=comp(x,{"sibling":ours["centered" if name=="causal" else "causal"]},geo)
                comparisons[name]=bench
            methods=ours|parents
            section["lights"][l]=dict(methods={k:dict(means=v.mean(0)[:(4 if geo else 2)].tolist(),
                pooled_db=(10*np.log10(255**2/v[:,4:].mean(0))).tolist()) for k,v in methods.items()},comparisons=comparisons)
        report[domain]=section
    (HERE/"results.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
