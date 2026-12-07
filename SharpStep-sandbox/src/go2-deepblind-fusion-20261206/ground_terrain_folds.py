"""Balanced family cross-validation of the five ground-plane predictors on existing development data."""
import json
import numpy as np
from ground_plane import ROOT,ARMS,projected_error
from ground_effects import PAIRS,compare
from study_data import HERE,save_json,write_rows
from selection import digest
from data import read

def run():
    import ground_plane as study
    banks=[]
    for name in ("train","development_validation"):
        with np.load(ROOT/name/"data.npz") as f:banks.append(dict(f))
    data={k:(banks[0][k] if k=="slices" else np.concatenate([b[k] for b in banks])) for k in banks[0]}
    meta={r["family"]:r["surface"] for r in read(HERE/"maneuvers/design.json")["clips"] if r["split"]=="development"}
    folds={}
    for terrain in ("flat","wave","uneven"):
        family=sorted(f for f,t in meta.items() if t==terrain)
        if len(family)!=6:raise ValueError(terrain)
        folds.update({f:i%3 for i,f in enumerate(family)})
    dest=ROOT/"balanced";dest.mkdir(exist_ok=True)
    save_json(dest/"folds.json",dict(family_folds=folds,terrain=meta,protocol=digest(ROOT/"cross-terrain-validation-protocol.txt")))
    pred={t:np.empty_like(data["targets"]) for t in ARMS}
    for fold in range(3):
        keep=np.array([folds[f]==fold for f in data["families"]]);p=dest/f"fold-{fold}";p.mkdir(exist_ok=True)
        a={k:(v if k=="slices" else v[~keep]) for k,v in data.items()};b={k:(v if k=="slices" else v[keep]) for k,v in data.items()}
        study.ROOT=p
        try:
            for t in ARMS:pred[t][keep],_=study.fit(a,b,t)
        finally:study.ROOT=ROOT
    np.savez(dest/"held-out-planes.npz",**pred)
    errors={t:projected_error(y,data["targets"],data["moments"]) for t,y in pred.items()}
    keys=np.flatnonzero((data["strong"]==1)&(data["pixels"]>0));records=[];summary=[]
    for group in ("all","flat","wave","uneven","fold-0","fold-1","fold-2"):
        selected=[k for k in keys if group=="all" or meta[data["families"][k]]==group or f"fold-{folds[data['families'][k]]}"==group]
        sets={t:{(data["families"][k],str(k),str(k)):v[k] for k in selected} for t,v in errors.items()}
        for a,b in PAIRS:
            value=compare(sets[a],sets[b])
            if not group.startswith("fold"):value["low"]=value["high"]=""
            records.append(dict(group=group,base=a,arm=b,**value))
        for t in ARMS:
            fam=sorted({data["families"][k] for k in selected})
            mse=np.mean([np.mean([errors[t][k] for k in selected if data["families"][k]==f]) for f in fam])
            summary.append(dict(group=group,arm=t,frames=len(selected),families=len(fam),inverse_depth_rms=np.sqrt(mse)))
    write_rows(dest/"gains.csv",records);write_rows(dest/"metrics.csv",summary)
if __name__=="__main__":run()
