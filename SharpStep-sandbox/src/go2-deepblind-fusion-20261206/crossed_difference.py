"""Estimate the change in incremental signal gains under motion/scene recombination."""
import numpy as np
from crossed_exposures import ROOT, SEED
from convergence_validation import PAIRS,load_frames
from study_data import HERE,ARMS,write_rows

def values(split,arm,crossed):
    base=ROOT if crossed else HERE/"calibration"
    if split=="historical":
        return load_frames(base/"fits"/f"usr-{arm}-{SEED}"/"validation.csv")
    name=arm if crossed else "calibration-usr-"+arm
    return load_frames(base/"maneuver-validation"/(name+".csv"))

def run():
    rows=[]
    for split in ("historical","maneuvers"):
        frames={(a,b):values(split,a,b) for a in ARMS for b in (False,True)}
        sample=set(next(iter(frames.values())))
        if any(set(source)!=sample for source in frames.values()):raise ValueError("Frame coverage")
        families=sorted({k[0] for k in sample})
        groups={f:sorted(k for k in sample if k[0]==f) for f in families}
        m={k:np.array([np.mean([v[key] for key in groups[f]]) for f in families]) for k,v in frames.items()}
        draw=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
        for base,new in PAIRS:
            def effect(cross):
                x,y=m[new,cross],m[base,cross]
                return 100*(1-x.mean()/y.mean()),100*(1-x[draw].mean(1)/y[draw].mean(1))
            old,b=effect(False);aug,c=effect(True);lo,hi=np.quantile(c-b,[.025,.975])
            rows.append(dict(split=split,base=base,arm=new,native_gain=old,crossed_gain=aug,
                             difference_pp=aug-old,low=lo,high=hi,frames=len(sample),families=len(families)))
    write_rows(ROOT/"difference-in-gains.csv",rows)
if __name__=="__main__":run()
