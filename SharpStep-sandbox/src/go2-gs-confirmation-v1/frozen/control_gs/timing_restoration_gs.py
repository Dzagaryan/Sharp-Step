"""Interleaved warmed sequential CPU stage timings; physical acquisition is separate."""
import argparse
import json
from time import perf_counter_ns
import cv2
import numpy as np
import torch

from restoration_gs import CORPUS,RUN,load_network,load_poses,rays,restore_frame


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    net = load_network(RUN/"shared.pt")
    with np.load(CORPUS/"frames/41.npz") as z:
        frames = z["blur_20ms"]
    poses = load_poses("41",False)[0]
    grid = rays()
    arms = ["A","body","S_joint","C_joint"]
    rng = np.random.default_rng(40217)
    intervals = {a:[] for a in arms}
    for i in range(56):
        k = 20+i
        for arm in rng.permutation(arms):
            pose = None if arm=="A" else poses[arm][k]
            clock = perf_counter_ns()
            restore_frame(frames,k,pose,grid,net)
            elapsed = (perf_counter_ns()-clock)*1e-6
            if i>=8:
                intervals[arm].append(elapsed)
    report = {k:{"n":len(ms),"p50_ms":np.median(ms),"p95_ms":np.quantile(ms,.95),"ms":ms}
              for k,ms in intervals.items()}
    report.update(device="cpu",threads=args.threads,scope="uint8 repack, geometry and single-frame decoder. No acquisition, forecaster, transfer or queue",source_clip="41",timing_unit="ms")
    (RUN/"cpu-stage-timing.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
