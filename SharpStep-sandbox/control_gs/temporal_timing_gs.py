"""Sequential matched CPU service replay, pinned by the caller to one logical CPU."""
import json
import os
from time import perf_counter_ns
import cv2
import numpy as np

from temporal_photon_gs import Fusion,OUT,source
from temporal_causal_gs import MotionInitializer,LiveTemporalGS,predict_nominal


def check_equivalence():
    path=source("01")
    with np.load(OUT/"01-2ms.npz") as f:raw=f["raw"]
    replay=MotionInitializer(path,2,"C");online_inputs=MotionInitializer(path,2,"C")
    original=Fusion("C",2,initializer=replay)
    online=LiveTemporalGS("C")
    worst=[]
    for i in range(len(raw)):
        center=(i+.5)/30.
        online_inputs.ensure(i)
        knots=predict_nominal(online_inputs.motion,center+.001,"C")
        test=online.restore(raw[i],center,2,knots)
        ref=original(raw[i],i)
        worst.append(int(np.abs(test.astype(np.int16)-ref.astype(np.int16)).max()))
    if max(worst)>0:raise RuntimeError(f"Online and registered replay differ: {worst}")
    return worst


def run():
    methods=("photon","rgb_flow","S","C","oracle2")
    cv2.setNumThreads(1)
    checked=check_equivalence()
    report={}
    for ms in (2,8):
        times={k:[] for k in methods}
        for j,clip in enumerate(("01","02","03")):
            path=source(clip)
            with np.load(path/"vision/frames.npz") as f:data={k:f[k] for k in ("raw","depth_z_m","rotation","origin")}
            if ms==2:
                with np.load(OUT/f"{clip}-2ms.npz") as f:raw=f["raw"]
            else:raw=data["raw"]
            order=methods[j:]+methods[:j]
            for method in order:
                for warmup in (True,False):
                    init=MotionInitializer(path,ms,method) if method in ("S","C") else None
                    proc=Fusion(method,ms,truth=data if method.startswith("oracle") else None,initializer=init)
                    for i,r in enumerate(raw[:5] if warmup else raw):
                        st=perf_counter_ns()
                        if init is not None:init.ensure(i)
                        proc(r,i)
                        cost=(perf_counter_ns()-st)*1.e-6
                        if not warmup:times[method].append(cost)
        report[str(ms)]={k:{"p50_ms":float(np.median(v)),"p95_ms":float(np.percentile(v,95)),"ms":v} for k,v in times.items()}
    (OUT/"matched-service.json").write_text(json.dumps({"scope":"Sequential with rotated order across three archives, not actuation. 108 real native frames per method per shutter. On S/C includes ingestion, feature inference, integration and optical refinement.", "cpu_affinity":sorted(os.sched_getaffinity(0)),
            "OpenCV_threads":cv2.getNumThreads(),"online_vs_replay_max_u8_per_frame":checked,"service":report},indent=2)+"\n")


if __name__=="__main__":run()
