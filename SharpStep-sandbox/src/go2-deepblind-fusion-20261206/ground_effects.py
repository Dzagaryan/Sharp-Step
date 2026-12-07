"""Pair ground-model residuals by frame and quantify the improvement per independent family."""
import csv
import numpy as np
from ground_plane import ROOT,projected_error
from convergence_validation import PAIRS,compare
from study_data import write_rows
def run():
    src=ROOT/"development_validation"
    with (src/"frames.csv").open() as f:keys=list(csv.DictReader(f))
    with np.load(src/"data.npz") as f:truth,mom,pix=f["targets"],f["moments"],f["pixels"]
    summaries=[]
    with np.load(ROOT/"validation-planes.npz") as pred:
        err={arm:projected_error(a,truth,mom) for arm,a in pred.items()}
        for group in ("all","strong","quiet"):
            selected=[i for i,row in enumerate(keys) if pix[i]>0 and (group=="all" or (int(row["strong"])==1)==(group=="strong"))]
            vals={arm:{(keys[i]["family"],keys[i]["route"],keys[i]["frame"]):e[i] for i in selected} for arm,e in err.items()}
            for a,b in PAIRS:summaries.append(dict(group=group,base=a,arm=b,**compare(vals[a],vals[b])))
    write_rows(ROOT/"inverse-depth-gains.csv",summaries)
if __name__=="__main__":run()
