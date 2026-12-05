"""Paired development benchmark for a fused CPU row projector. Build in a temporary directory."""
from collections import deque
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_pilot import (A, B, BOTH, CHECKPOINT, CONDITIONS, DATASETS, EVAL, LIB, RUNS, SPAN, TRAIN,
                       MotionFields, camera_track, command_stream, fit, grayscale, load_models,
                       load_rollouts, load_stance_clock, maneuver_windows, read, reference_tracks, sha,
                       score_track_endpoints, with_stance_stream)
from model import row_batch
from time_cpu import armed_weights, cpu_snapshot, one


class FusedFields:
    def __init__(self, dll, original):
        self.grid = dll.sharpstep_grid
        self.ptr = ctypes.POINTER(ctypes.c_float)
        self.grid.argtypes = ([self.ptr] + [ctypes.c_int]*3 + [ctypes.c_float]*5 +
                              [ctypes.c_int, self.ptr, self.ptr])
        self.grid.restype = None
        self.original = original

    def __call__(self, frame, pose, rectify=True, oracle_depth=None):
        if oracle_depth is not None or pose.shape[0] != 1 or pose.device.type != "cpu" or not pose.is_contiguous():
            raise ValueError("Single CPU frame and fixed calibration required")
        _, _, height, width = frame.shape
        normalized = torch.empty((1,height,width,2), dtype=torch.float32)
        flow = torch.empty((1,4,height,width), dtype=torch.float32)
        ptr = lambda x: ctypes.cast(x.data_ptr(), self.ptr)
        orig = self.original
        self.grid(ptr(pose), pose.shape[1], height, width, orig.depth_m, orig.focal, orig.span_s,
                  orig.readout_s, orig.exposure_s, torch.get_num_threads(), ptr(normalized), ptr(flow))
        out = F.grid_sample(frame, normalized, mode="bilinear", padding_mode="border", align_corners=True) if rectify else frame
        return out, flow


def evaluate(dll):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    m_train, m_test = [read(p/"manifest.json") for p in DATASETS]
    m_train["clips"] = [c for c in m_train["clips"] if c["split"]=="train"]
    assert {c["seed"] for c in m_train["clips"]} == {7401,7411,7421}
    assert {c["seed"] for c in m_test["clips"]} == {7462,7471,7481}
    params = fit(load_rollouts(DATASETS[0], RUNS, m_train, SPAN))
    records = load_rollouts(EVAL, RUNS, m_test, SPAN)
    orig = MotionFields(216,384,.020,.010)
    fused = FusedFields(dll,orig)
    variants = {"torch":orig, "fused":fused}
    net = load_models([CHECKPOINT],TRAIN/"models","cpu")[0][CHECKPOINT]
    rows = row_batch([0],216,216,"cpu")
    scale = np.load(LIB/"imu_scale.npy")
    full_arm = "C_full_10Hz_20ms_wait0"
    cases = [(arm,impl) for arm in (B,full_arm) for impl in variants]
    clock = load_stance_clock(LIB)
    pair_results = []
    rank_counts = {f"{a}/{b}":[0]*4 for a,b in cases}
    start_host = cpu_snapshot()
    for k,clip in enumerate(m_test["clips"]):
        key = clip["seed"],clip["raw_index"]
        record = with_stance_stream(records[key],clock)
        stream = CONDITIONS["10Hz_20ms"].stream(record["time"],record["imu"],scale,np.random.default_rng([741,*key]))
        cfg = {full_arm:(stream,0,armed_weights("10Hz_20ms",0))}
        command = command_stream(record)
        states = {(a,b):deque(maxlen=3) for a,b in cases}
        windows = maneuver_windows(clip,RUNS,record["center"])
        first = len(record["center"])//2 if clip["profile"]=="steady" else min(int(w[1][0]) for w in windows)
        with np.load(EVAL/clip["clip"]) as z:
            frames = z["combined"]
            ref = z["target"][first:first+32]
            depth = z["depth"][first:first+12]
        valid_field_max = 0
        # Probe intermediate fields on actual GT trajectories solely for numerical validation.
        for pose in record["target"][first:first+32:4]:
            pose = torch.as_tensor(pose[None],dtype=torch.float32)
            dummy = torch.zeros(1,3,216,384)
            _,f0 = orig(dummy,pose)
            _,f1 = fused(dummy,pose)
            valid_field_max = max(valid_field_max,float((f0-f1).abs().max()))
        outcomes = {a: {"times":[], "differences_rgb_codes":0,"total_rgb_codes":0,"max_abs_rgb":0} for a in (B,full_arm)}
        for i in range(first-8,first+32):
            offset = (i-first+k)%4
            ordered = cases[offset:]+cases[:offset]
            if ((i-first)//4+k)%2: ordered.reverse()
            current = {}
            for rank,(arm,impl) in enumerate(ordered):
                timing,img = one(frames[i],i,record,command,params,cfg,arm,states[arm,impl],variants[impl],net,rows)
                current[arm,impl] = (timing,img)
                if i>=first:
                    rank_counts[f"{arm}/{impl}"][rank] += 1
            if i<first: continue
            for arm in (B,full_arm):
                entry = outcomes[arm]
                ref_t,src = current[arm,"torch"]
                fast_t,fast = current[arm,"fused"]
                diff = np.abs(src.astype(np.int16)-fast.astype(np.int16))
                entry["max_abs_rgb"] = max(entry["max_abs_rgb"],int(diff.max()))
                entry["differences_rgb_codes"] += int(np.count_nonzero(diff))
                entry["total_rgb_codes"] += int(diff.size)
                per_impl = []
                for label,(timing,img) in zip(("torch","fused"),((ref_t,src),(fast_t,fast))):
                    delta = (ref[i-first,8:-8,8:-8].astype(np.float32)-img[8:-8,8:-8])/255
                    psnr = float(-10*np.log10(np.mean(delta*delta)))
                    per_impl.append([*timing[:4],psnr])
                    if i-first < 12:
                        entry.setdefault(label+"_gray",[]).extend(grayscale(img[None]))
                entry["times"].append(per_impl)
        origins,rot = camera_track(clip,RUNS)(record["center"][first:first+12])
        sharp = grayscale(ref[:12])
        truth,_,_ = reference_tracks(sharp[0],depth,origins,rot,max_depth=1)
        for arm,e in outcomes.items():
            images = {"sharp":sharp, "torch":e.pop("torch_gray"), "fused":e.pop("fused_gray")}
            alive,eligible,drift = score_track_endpoints(images,truth,2,2)
            e["tracks"]={"eligible": int(eligible.sum()),
                         "endsum":{m:float(sum(drift[m])) for m in variants},
                         "retained":{m:int(alive[m][-1,eligible].sum()) for m in variants}}
        pair_results.append({"seed":key[0],"clip":clip["clip"],"field_max_px":valid_field_max,"arms":outcomes})
        print(clip["clip"],flush=True)
    summary = {}
    for a in (B,full_arm):
        records_arm = [r["arms"][a] for r in pair_results]
        by_seed = []
        for seed in (7462,7471,7481):
            recs = [r["arms"][a] for r in pair_results if r["seed"]==seed]
            times = np.concatenate([r["times"] for r in recs])
            def timing_queue(e):
                x = np.array(e["times"])
                lat = x[0,:,3].copy()
                series = [lat]
                for v in x[1:,:,3]:
                    lat = v+np.maximum(lat-1000/30,0)
                    series.append(lat)
                return series
            q = np.concatenate([timing_queue(r) for r in recs])
            keep = sum(r["tracks"]["eligible"] for r in recs)
            by_seed.append({"p95_components":np.percentile(times[:,:,:4],95,axis=0),
                            "p95_latency":np.percentile(q,95,axis=0),"psnr":np.mean(times[:,:,4],axis=0),
                            "deadline_frac":np.mean(q<=1000/30,axis=0),
                            "track":[sum(r["tracks"]["endsum"][m] for r in recs)/keep for m in variants],
                            "retention":[sum(r["tracks"]["retained"][m] for r in recs)/keep for m in variants]})
        summary[a]={key:np.mean([s[key] for s in by_seed],axis=0).tolist() for key in by_seed[0]}
        changed=sum(r["differences_rgb_codes"] for r in records_arm)
        n=sum(r["total_rgb_codes"] for r in records_arm)
        summary[a].update(max_rgb_delta=max(r["max_abs_rgb"] for r in records_arm),fraction_changed=changed/n)
    assert all(len(set(v))==1 for v in rank_counts.values())
    result={"design":"3 pinned physical cores, 8 warmup then 32 frames per arm and clip. Torch/fused columns. Timings motion, guidance/stack, net/output, total in ms. PSNR computed on final uint8 RGB. 30fps queue starts empty per clip. Endpoint errors in px at width 192.",
            "host":{"start":start_host,"end":cpu_snapshot(),"threads":torch.get_num_threads(),"affinity":sorted(os.sched_getaffinity(0))},
            "geometry_sha256":sha(HERE/"geometry.cpp"), "field_max_px":max(r["field_max_px"] for r in pair_results),
            "summary":summary,"position_counts":rank_counts,"clips":pair_results}
    (HERE/"result.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(summary, flush=True)
    # Numerical acceptance for a substitution on these recordings. Speed is reported separately.
    assert result["field_max_px"] <= .001
    for arm,s in summary.items():
        assert s["max_rgb_delta"] <= 1 and s["fraction_changed"] <= .0001
        assert abs(s["track"][0]-s["track"][1]) <= .002 and abs(s["psnr"][0]-s["psnr"][1]) <= .01


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="sharpstep-geom-") as tmp:
        lib=Path(tmp)/"geometry.so"
        subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-fPIC","-shared","-fopenmp",
                        str(HERE/"geometry.cpp"),"-o",str(lib)],check=True)
        evaluate(ctypes.CDLL(str(lib)))
