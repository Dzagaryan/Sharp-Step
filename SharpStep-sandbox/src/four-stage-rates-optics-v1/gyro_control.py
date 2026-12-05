"""Secondary fast/direct gyroscope comparator frozen by TRAIN only."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import cv2
import numpy as np
from run import CONDS,HERE,Profile,StreamPredictor,project_refs,score_arm
from gyro import PhysicalGyroPredictor


def worker(route):
    os.sched_setaffinity(0,{2*(route-51)})
    cv2.setNumThreads(1)
    with np.load(HERE/"acquisitions"/f"{route}.npz") as source:
        data={k:source[k] for k in source}
    gt=project_refs(data)
    model=PhysicalGyroPredictor(route)
    folder=HERE/"gyro-control"/"scores"/str(route);folder.mkdir(parents=True,exist_ok=True)
    for (rates,lag,phase) in CONDS:
        if rates not in ((200,200,200),(10,20,10)) or lag not in (0,20):continue
        profile=Profile(*rates,lag,phase); suffix="-".join(map(str,rates))+f"_d{lag}_p{phase}"
        for mode in ("A","B","V"):
            if mode=="A" and (rates,lag,phase)!=CONDS[0]:continue
            for adaptive in (True,False):
                policy="adaptive" if adaptive else "fixed"
                tag=f"{mode}_{policy}_{suffix}"
                path=folder/(tag+".json")
                if path.exists():continue
                if mode=="A":
                    content=json.loads((HERE/"scores"/str(route)/(tag+".json")).read_text())
                else:
                    content=score_arm(route,data,gt,model,mode,profile,adaptive,"gyro_"+tag)
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(content,separators=(",",":"),allow_nan=False)+"\n");tmp.replace(path)
    print(route,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(10) as pool: list(pool.map(worker,range(51,61)))
    from summary import summarize
    summarize(HERE/"gyro-control"/"scores",HERE/"gyro-control")
