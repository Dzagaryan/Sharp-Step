"""Interleaved CPU service timing for learned spatial confidence and four-step GS solver."""
import json
from time import perf_counter_ns

import cv2
import numpy as np

from spatial_gate_gs import (OUT,blend,checked_path,estimate_inputs,load_poses,lookup_indices,
                             restored)


class SpatialGSDecoder:
    """Use the same frozen object with S/C pose. With RGB-only, set motion=None."""
    def __init__(self):
        self.depth=cv2.ml.RTrees_load(str(OUT/"depth-all.xml"))
        with np.load(OUT/"gate.npz") as z:self.tables={k:z[k] for k in z}
        self.scales=json.loads((OUT/"scales.json").read_text())

    def restore(self,raw,motion=None,unit=False):
        group="image" if motion is None else "motion"
        a=1. if unit else self.scales[group]
        if not a:
            return raw.copy()
        dep,known=estimate_inputs(raw,self.depth)
        delta=restored(raw,motion,dep).astype(np.float32)-raw
        return blend(raw,delta,self.tables[group][lookup_indices(known,delta)],a)


def record():
    cv2.setNumThreads(1)
    with np.load(checked_path("01")) as z:images=z["blur_20ms"]
    poses=load_poses("01",False)[0]["C_joint"]
    net=SpatialGSDecoder()
    times={k:[] for k in ("depth_rgb_features","solver","gate_lookup_and_blend","total_nonzero","deployed_total")}
    for i in range(28):
        k=20+i;raw=images[k];pose=poses[k]
        a=perf_counter_ns()
        d,kmap=estimate_inputs(raw,net.depth);b=perf_counter_ns()
        diff=restored(raw,pose,d).astype(np.float32)-raw;c=perf_counter_ns()
        blend(raw,diff,net.tables["motion"][lookup_indices(kmap,diff)],1)
        e=perf_counter_ns()
        net.restore(raw,pose);f=perf_counter_ns()
        if i>=4:
            for name,ns in zip(times,[b-a,c-b,e-c,e-a,f-e]):times[name].append(ns*1e-6)
    metrics={k:dict(p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),ms=v) for k,v in times.items()}
    (OUT/"timing.json").write_text(json.dumps(dict(clip="01",frames=24,warmup=4,GPU=False,OpenCV_threads=1,
        scope="native CPU frame service from available RGB and pose, no capture, estimator, queue or control",
        timing=metrics),indent=2)+"\n")


if __name__=="__main__":record()
