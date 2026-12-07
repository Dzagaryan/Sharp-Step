"""Separate changes in RGB architecture accuracy from changes in the value of its direct inputs."""
import numpy as np
from study_data import HERE,ARMS,write_rows
from screen import SEEDS
from convergence_validation import compare,load_frames,PAIRS

ROOT=HERE/"ground-optics"
def run():
    output=[];interactions=[]
    for split in ("historical","maneuvers"):
        scores={}
        for arm in ARMS:
            old=HERE/"calibration";new=ROOT
            if split=="historical":
                a=old/"fits"/f"usr-{arm}-{SEEDS[0]}"/"validation.csv"
                b=new/"fits"/f"ground-{arm}-{SEEDS[0]}"/"validation.csv"
            else:
                a=old/"maneuver-validation"/("calibration-usr-"+arm+".csv");b=new/"maneuver-validation"/(arm+".csv")
            if not (a.is_file() and b.is_file()):return False
            scores[0,arm],scores[1,arm]=load_frames(a),load_frames(b)
        for arm in ARMS:output.append(dict(split=split,arm=arm,**compare(scores[0,arm],scores[1,arm])))
        for a,b in PAIRS:
            keys=sorted(scores[0,a]);families=sorted({k[0] for k in keys})
            allcols=[scores[r,arm] for r in (0,1) for arm in (a,b)]
            if any(set(col)!=set(keys) for col in allcols):raise ValueError((split,a,b))
            aggregate=np.array([[np.mean([col[k] for k in keys if k[0]==f]) for col in allcols] for f in families])
            draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
            def gains(m):return 100*(1-m[...,1]/m[...,0]),100*(1-m[...,3]/m[...,2])
            old,new=gains(aggregate.mean(0));u,v=gains(aggregate[draws].mean(1));lo,hi=np.quantile(v-u,[.025,.975])
            interactions.append(dict(split=split,base=a,arm=b,baseline_gain=old,ground_gain=new,difference_pp=new-old,
                                     low=lo,high=hi,frames=len(keys),families=len(families)))
    write_rows(ROOT/"architecture-gains.csv",output);write_rows(ROOT/"signal-interaction.csv",interactions)
    return True

if __name__=="__main__":
    from followup_jobs import wait_for,publish
    wait_for(run);publish()
