"""Estimate how the gain from an input changes between high-visibility-loss frames and other strong frames."""
import numpy as np
from shutter_visibility import ROOT, HERE, ARMS, PAIRS, FIELDS, rows, load_frames, write_rows


def measure():
    labels=rows(ROOT/"development_validation-frames.csv")
    results=[]
    for model in ("ground-optics","calibration","long-budget"):
        root=HERE/model/"maneuver-validation"
        values={a:load_frames(root/((a if model=="ground-optics" else model+"-usr-"+a)+".csv")) for a in ARMS}
        for field in FIELDS:
            buckets={}
            for r in labels:
                key=r["family"],r["route"],r["frame"]
                buckets.setdefault((r["family"],int(r["high_"+field])),[]).append(key)
            families=sorted({f for f,k in buckets if (f,1-k) in buckets})
            draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
            for a,b in PAIRS:
                def gains(high):
                    scores=np.array([[np.mean([values[t][k] for k in buckets[f,high]]) for t in (a,b)] for f in families])
                    point=scores.mean(0);dist=scores[draws].mean(1)
                    return 100*(1-point[1]/point[0]),100*(1-dist[:,1]/dist[:,0])
                high,hd=gains(1);other,od=gains(0)
                lo,hi=np.quantile(hd-od,[.025,.975])
                results.append(dict(model=model,criterion=field,common_families=len(families),
                                    high_frames=sum(len(buckets[f,1]) for f in families),other_frames=sum(len(buckets[f,0]) for f in families),
                                    base=a,arm=b,high_gain=high,other_gain=other,difference_pp=high-other,low=lo,high=hi))
    write_rows(ROOT/"interaction.csv",results)


if __name__=="__main__":measure()
