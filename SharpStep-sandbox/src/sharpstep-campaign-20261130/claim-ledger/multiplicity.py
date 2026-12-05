"""Familywise sensitivity of the archived registered unit-level benefits."""
from collections import defaultdict
from pathlib import Path
import csv
import json
from scipy.stats import binom

HERE=Path(__file__).resolve().parent


def holm(p):
    out=[1.0]*len(p)
    floor=0
    for rank,i in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        floor=max(floor,min(1.,(len(p)-rank)*p[i]))
        out[i]=floor
    return out


def plan(prob,alpha):
    for n in range(1,501):
        cut=int(binom.isf(alpha,n,.5))+1
        power=float(binom.sf(cut-1,n,prob))
        if power>=.8:
            return dict(missions=n,successes=cut,power=power)
    raise RuntimeError("Search bounds exceeded")


def main():
    stats=json.loads((HERE/"stats.json").read_bytes())
    grouped=defaultdict(dict)
    with (HERE/"paired.csv").open() as f:
        for row in csv.DictReader(f):
            cases=grouped[row["contrast"]]
            assert row["id"] not in cases
            cases[row["id"]]=float(row["gain"])
    assert len(grouped)==len(stats)==73
    accepted={"registered","registered primary","registered secondary"}
    tests=[]
    for name,r in stats.items():
        vals=list(grouped[name].values())
        assert len(vals)==r["n"]
        for hypothesis,cut in (("positive",0),("practical",r.get("practical_cut"))):
            tested=r["interval_model"]=="iid" and r["role"] in accepted and cut is not None
            wins=sum(y>cut+1e-10 for y in vals) if cut is not None else None
            p=float(binom.sf(wins-1,len(vals),.5)) if tested else 1.
            tests.append(dict(contrast=name,hypothesis=hypothesis,threshold=cut,n=len(vals),wins=wins,
                              role=r["role"],unit_model=r["interval_model"],tested=tested,p=p))
    for row,p in zip(tests,holm([t["p"] for t in tests])):
        row["holm_p"]=p
    counts={h:{k:sum(t["hypothesis"]==h and t["tested"] and t[k]<=.05 for t in tests) for k in ("p","holm_p")}
            for h in ("positive","practical")}
    powers={p:{a:plan(p,a) for a in (.05,.05/146)} for p in (.7,.75,.8,.9)}
    result=dict(family_size=len(tests),tested=sum(t["tested"] for t in tests),counts=counts,tests=tests,power=powers)
    (HERE/"multiplicity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
