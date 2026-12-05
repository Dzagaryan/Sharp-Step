"""Rank archived competitors by the same strong-frame validation criterion."""
import numpy as np
import torch
from envrun import ROOT,OLD
from bank import Bank
from interventions import record
from pipeline import Pipeline
from data import dump

def run():
    v=Bank("validation")
    records={};metrics={}
    for n in range(1,5):
        key=f"blind-a{n}-w16"
        pipe=Pipeline(key)
        means={}
        records[key]=[]
        for r in v.routes:
            recording=record(r.r)
            for j in np.flatnonzero(r.strength>=4.37):
                center=(r.r["ids"][j]+.5)/30
                out,_=pipe.restore(r.x[j],recording,center)
                e=float(np.square(out.astype(float)-r.y[j]).mean())
                means.setdefault(r.r["family"],[]).append(e)
                records[key].append(dict(route=r.r["key"],frame=r.r["ids"][j],mse=e))
        metrics[key]=float(np.mean([np.mean(v) for v in means.values()]))
    dump(ROOT/"historical"/"strong-validation.json",dict(mse=metrics,frames=records))
    print(metrics,flush=True)
if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True;run()
