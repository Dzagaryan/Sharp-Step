from time import perf_counter_ns
import os
from pathlib import Path
import cv2
import numpy as np
from decoder import HERE,ORIGINAL,isotropic,motion_basis,restore,get_bands
from experiment import groups,assets,ref,save

def run():
    assert len(os.sched_getaffinity(0))==1
    cv2.setNumThreads(1)
    weights=ref.read(HERE/"weights.json")["coefficients"]["five-near"]["near"]
    methods=["raw-copy","FastS","fiveS","fiveC"];times={m:[] for m in methods};rows=[]
    def transform(frame,pose):
        x=frame.astype("f4");v=motion_basis(x,pose,"near")[1]
        return restore(x,[*isotropic(x),v],weights)
    for j,meta in enumerate([m for m in groups() if m["split"] in ("test","validation")]):
        raw,_,_,_,poses,_,_=assets(meta)
        if j==0:
            for i in (1,8,64):ORIGINAL.restore(raw[i],poses["S"][i]);transform(raw[i],poses["S"][i])
        for i in (8,64,137):
            rotation=(len(rows)//len(methods))%len(methods)
            for m in methods[rotation:]+methods[:rotation]:
                frame=raw[i];source=poses["C" if m=="fiveC" else "S"][i]
                t=perf_counter_ns()
                if m=="raw-copy":answer=frame.copy()
                elif m=="FastS":answer=ORIGINAL.restore(frame,source)
                else:answer=transform(frame,source)
                ms=(perf_counter_ns()-t)/1.e6
                if m.startswith("five"):
                    x=frame.astype("f4");other=restore(x,[*isotropic(x),get_bands(x,source)["five-near"]],weights)
                    np.testing.assert_array_equal(answer,other)
                times[m].append(ms)
                rows.append(dict(clip=meta["clip_id"],frame=i,method=m,ms=ms,sha=ref.rgbsha(answer)))
    metrics={m:dict(n=len(v),median_ms=float(np.quantile(v,.5,method="inverted_cdf")),p95_ms=float(np.quantile(v,.95,method="inverted_cdf"))) for m,v in times.items()}
    save(HERE/"digital.json",dict(cpu=sorted(os.sched_getaffinity(0)),rows=rows,metrics=metrics))
if __name__=="__main__":run()
