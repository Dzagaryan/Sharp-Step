"""Resample independent pairs of families when motions and scenes are reciprocally recombined."""
from collections import defaultdict
import csv
import json
from itertools import chain
import numpy as np
from study_data import HERE,write_rows
from convergence_validation import PAIRS

ROOT=HERE/"matched-motion-validation"
def reaggregate():
    out=[]
    for regime in ("calibration","crossed-exposures"):
        path=ROOT/f"{regime}-frames.csv"
        by=defaultdict(dict);partners={};clusters=defaultdict(set)
        with path.open() as f:
            for r in csv.DictReader(f):
                key=(r["arm"],r["condition"]);fid=(r["family"],r["route"],r["frame"])
                if fid in by[key]:raise ValueError((key,fid))
                by[key][fid]=float(r["mse"])
                a,b=r["family"],r["center_family"]
                if a==b or (a in partners and partners[a]!=b):raise ValueError((a,b))
                partners[a]=b;clusters[tuple(sorted((a,b)))].add(a)
        if len(clusters)!=3 or any(v!=set(k) for k,v in clusters.items()):raise ValueError(clusters)
        fam=sorted(partners);boot=np.random.default_rng(126206).integers(len(clusters),size=(20000,len(clusters)))
        groups=sorted(clusters)
        terms=[(a,b,"native","native") for a,b in PAIRS]
        terms.extend(("full","full",m,"native") for m in ("path_from_same_scene","commands_from_same_scene","sensors_from_same_scene","all_from_same_scene"))
        reference=by["rgb","native"].keys()
        if any(records.keys()!=reference for records in by.values()):raise ValueError("Frame coverage")
        family_means={}
        for key,records in by.items():
            fm={f:np.mean([v for (fr,route,j),v in records.items() if fr==f]) for f in fam}
            family_means[key]=np.array([np.mean([fm[f] for f in g]) for g in groups])
        for a,b,old,new in terms:
            x,y=family_means[b,new],family_means[a,old]
            lo,hi=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975])
            out.append(dict(training=regime,base=a,arm=b,base_condition=old,condition=new,frames=len(reference),
                            physical_families=len(fam),independent_family_pairs=len(groups),mse_base=y.mean(),mse_new=x.mean(),
                            gain=100*(1-x.mean()/y.mean()),low=lo,high=hi))
    write_rows(ROOT/"gains.csv",out)
if __name__=="__main__":reaggregate()
