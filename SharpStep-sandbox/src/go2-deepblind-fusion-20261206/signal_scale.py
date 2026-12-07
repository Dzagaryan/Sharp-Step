"""Measure whether a global gain on a frozen network's measured direct response could correct its direction."""
from collections import defaultdict
import csv
import numpy as np
from selection import digest
from study_data import HERE, write_rows

ROOT=HERE/"signal-scale"
SOURCES=HERE/"signal-response"
CONDITIONS=("no_path","no_commands","no_sensors")
RECIPES=("one__spectrum","two__usr","cal__usr","long__usr","phase__phase")


def evaluate():
    scores=[];folds=[]
    for recipe in RECIPES:
        path=SOURCES/recipe/"interventions-frames.csv"
        by=defaultdict(list)
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if r["condition"] in CONDITIONS:
                    by[r["condition"],r["family"]].append([float(r[k]) for k in ("mse_wrong","mse_native","alignment","output_delta_mse")])
        for condition in CONDITIONS:
            fam=sorted(f for mode,f in by if mode==condition)
            if len(fam)!=6 or sum(len(by[condition,f]) for f in fam)!=87:
                raise ValueError("Incomplete original historical validation")
            data=np.array([np.mean(by[condition,f],axis=0) for f in fam])
            a,b,align,energy=data.T
            np.testing.assert_allclose(a-align+energy,b,atol=1.e-10,rtol=0)
            if energy.min()<=0:raise ValueError("Zero signal response")
            best=align.mean()/(2*energy.mean())
            opt=a-best*align+best**2*energy
            cv=[]
            for j,f in enumerate(fam):
                other=np.arange(len(fam))!=j
                mult=align[other].mean()/(2*energy[other].mean())
                held=a[j]-mult*align[j]+mult**2*energy[j]
                folds.append(dict(recipe=recipe,condition=condition,held_out_family=f,alpha=mult,
                                  mse_off=a[j],mse_on=b[j],mse_scaled=held))
                cv.append(held)
            cv=np.asarray(cv)
            scores.append(dict(recipe=recipe,condition=condition,frames=87,families=6,
                               mse_off=a.mean(),mse_on=b.mean(),mse_ideal=opt.mean(),mse_crossvalidated=cv.mean(),
                               best_alpha=best,native_gain=100*(1-b.mean()/a.mean()),ideal_gain=100*(1-opt.mean()/a.mean()),
                               crossvalidated_gain=100*(1-cv.mean()/a.mean()),ideal_extra_vs_native=100*(1-opt.mean()/b.mean()),
                               protocol_sha256=digest(ROOT/"protocol.txt"),source_sha256=digest(path)))
    write_rows(ROOT/"validation.csv",scores)
    write_rows(ROOT/"held-out-families.csv",folds)


if __name__=="__main__":evaluate()
