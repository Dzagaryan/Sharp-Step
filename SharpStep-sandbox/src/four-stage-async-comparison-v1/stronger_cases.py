"""Post-hoc estimator sensitivity in the two named interior profiles, using frozen gyro fit."""
import sys
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent;BASE=HERE.parent/"four-stage-rates-optics-v1"
sys.path.insert(0,str(BASE))
from run import Profile, score_arm, project_refs
from gyro import PhysicalGyroPredictor


def worker(route):
    os.sched_setaffinity(0,{2*(route-51)});cv2.setNumThreads(1)
    with np.load(BASE/"acquisitions"/f"{route}.npz") as a:data={k:a[k] for k in a}
    truth=project_refs(data);pred=PhysicalGyroPredictor(route)
    folder=HERE/"stronger-cases"/str(route);folder.mkdir(parents=True,exist_ok=True)
    for rates in ((50,50,50),(200,200,10)):
        profile=Profile(*rates,0,0);suffix="-".join(map(str,rates))+"_d0_p0"
        for pol in (False,True):
            policy="adaptive" if pol else "fixed"
            for arm in 'BV':
                tag=f"{arm}_{policy}_{suffix}"
                obs=score_arm(route,data,truth,pred,arm,profile,pol,tag)
                (folder/(tag+".json")).write_text(json.dumps(obs,separators=(",",":"))+"\n")

if __name__=="__main__":
    with ProcessPoolExecutor(8) as pool:list(pool.map(worker,range(51,61)))
    from analyze import analyze
    out=analyze(HERE/"stronger-cases",True)
    (HERE/"stronger-cases.json").write_text(json.dumps(out,indent=2)+"\n")
