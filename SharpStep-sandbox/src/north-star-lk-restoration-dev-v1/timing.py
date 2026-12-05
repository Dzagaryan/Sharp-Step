import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import cv2

from evaluate import ROOT, OPTICAL, load_model, recover
sys.path.insert(0, str(ROOT.parents[1]/"control_gs"))
from photon_restore import filter_rgb


def main():
    cpu_mask = sorted(os.sched_getaffinity(0))
    assert cpu_mask == [24]
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = {m:load_model(m) for m in ("color","lk")}
    rng = np.random.default_rng(604122)
    frames = []
    batch_version = {}
    for path in sorted(OPTICAL.glob("*-hold.npz")):
        with np.load(path) as z:
            for ms in (2,8):
                group=z[f"raw{ms}"][6:18]
                wiener=z[f"photon{ms}"][6:18]
                candidate={m:recover(model,group,wiener,ms) for m,model in models.items()}
                for idx in (0,11):
                    key=(path.stem,idx+36,ms)
                    frames.append((key,group[idx],wiener[idx]))
                    for m,b in candidate.items():
                        batch_version[key,m]=b[idx]
    assert len(frames)==48
    names=("photon","color","lk")
    samples={m:[] for m in names}
    changed={m:0 for m in models}
    maximum={m:0 for m in models}
    orders=list(itertools.permutations(names))
    for key,raw,control in frames:
        ms=key[-1]
        expected={}
        for order in [names]+[orders[i] for i in rng.permutation(len(orders))]:
            warmup=not expected
            for m in order:
                begin=time.perf_counter_ns()
                img=filter_rgb(raw,1000,ms)
                if m!="photon":
                    img=recover(models[m],raw[None],img[None],ms)[0]
                elapsed=(time.perf_counter_ns()-begin)/1e6
                if warmup:
                    expected[m]=img.copy()
                    if m=="photon":
                        np.testing.assert_array_equal(control,img)
                    else:
                        d=np.abs(img.astype("i2")-batch_version[key,m].astype("i2"))
                        changed[m]+=int(np.count_nonzero(d))
                        maximum[m]=max(maximum[m],int(d.max()))
                else:
                    np.testing.assert_array_equal(img,expected[m])
                    samples[m].append(elapsed)
    out=dict(cpu=cpu_mask,frames=len(frames),component_count=48*216*384*3,
             changed_single_vs_batch3=changed,maximum_difference_u8=maximum,
             measured={m:dict(count=len(v),median_ms=float(np.median(v)),
                              p95_ms=float(np.quantile(v,.95,method="inverted_cdf"))) for m,v in samples.items()})
    (ROOT/"timings.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
