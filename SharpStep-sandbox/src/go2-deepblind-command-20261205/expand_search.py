"""Prespecified mechanistic follow-up on validation and its equal-budget controls."""
import numpy as np
from envrun import ROOT
from fit_study import config,fit,SEEDS,ARMS,where,Bank
from data import dump,read

def run():
    config()
    train,val=Bank("train"),Bank("validation")
    for seed in SEEDS:
        for arch in ("inverse","consistency"):
            for arm in ARMS:fit(arch,arm,seed,train,val)
            fit(arch+"_oracle","B",seed,train,val)
        for arm in ARMS:fit("no_delta",arm,seed,train,val)
    first=read(ROOT/"validation-selection.json")
    vals=first["mean_validation"]
    for arch in ("inverse","consistency","no_delta"):
        vals[arch]={arm:float(np.mean([read(where(arch,arm,seed)/"done.json")["val"] for seed in SEEDS])) for arm in ARMS}
    selected={arm:min(vals,key=lambda a:vals[a][arm]) for arm in ARMS}
    dump(ROOT/"selection-expanded.json",dict(selected=selected,mean_validation=vals,seeds=SEEDS))
if __name__=="__main__":run()
