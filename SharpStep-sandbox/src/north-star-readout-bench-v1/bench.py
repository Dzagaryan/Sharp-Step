"""Paired one-core benchmark on registered raw frames, holding causal motion maps fixed."""
import argparse
import ctypes
from collections import defaultdict
from functools import partial
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJ = RUNS.parent
sys.path[:0] = [str(RUNS/"north-star-command-live-dev-v1"), str(PROJ/"control_gs"), str(PROJ)]
from heads import LiveHead
import photon_servo
from photon_restore import filter_rgb
from render import FX, CX, CY
from optimized import filter_image

MODES = ["published", "fused", "box", "columns", "columns_exact"]
IMPLEMENTATION = {"published":filter_rgb, **{m:partial(filter_image,mode=m) for m in MODES[1:]}}
INPUTS = {}
REPEATS = 12
IDS = (0,36,54,70)


def digest(path):
    s = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            s.update(b)
    return s.hexdigest()


def save_json(out, name, data):
    (out/name).write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


def sha(pixel):
    return hashlib.sha256(np.ascontiguousarray(pixel)).hexdigest()


def qs(values):
    x = np.asarray(values)
    return dict(p50=float(np.percentile(x,50,method="inverted_cdf")),
                p95=float(np.percentile(x,95,method="inverted_cdf")), min=float(x.min()), max=float(x.max()))


def maps_for(head, pose, ms):
    if not np.any(pose):
        return None
    maps = []
    for end in head.endpoints(pose, ms):
        rot = Rotation.from_rotvec(end[3:]).as_matrix().astype("f4")
        xyz = cv2.transform(head.decoder.points-end[:3].astype("f4"),rot.T)
        scale = -FX/np.maximum(xyz[:,:,0],.1)
        u = (CX+xyz[:,:,1]*scale).astype("f4")
        v = (CY+xyz[:,:,2]*scale).astype("f4")
        maps.append(cv2.convertMaps(u,v,cv2.CV_16SC2))
    return maps


def load_case(case, d):
    doc = json.loads((case/"vision/camera.json").read_text())
    ident = json.loads((case/"identity.json").read_text())
    locations = ["physics/trajectory.npz", "vision/camera.npz", "vision/camera.json",
                 "vision/exposure-clock.npz", "wall-clock.npz", "identity.json"]
    for name in locations:
        path = case/name
        INPUTS[os.path.relpath(path,HERE)] = digest(path)
    with np.load(case/"physics/trajectory.npz") as z:
        t, imu, joint, stance = z["time_s"], z["imu"][0], z["joints"][0], z["contacts_n"][0]
    with np.load(case/"vision/camera.npz") as z:
        rgb = z["raw_rgb"][list(IDS)].copy()
    with np.load(case/"vision/exposure-clock.npz") as z:
        center = z["center_native_s"]
        stamp = z["capture_complete_native_s"]
        publish = z["published_host_s"]
        enhanced = z["enhanced_ready_host_s"]
        raw = z["raw_ready_host_s"]
    with np.load(case/"wall-clock.npz") as z:
        tick = z["native_time_s"]
        host = z["observed_host_monotonic_s"]
    # All sensor channels are populated with the original gating and delivery delays.
    head = LiveHead(d,doc["seed"],"sensor",102,capture="motion_s",restoration="photon_s",
                    light=1000,subframes=24,trace_only=True)
    k=0
    records=[]
    for slot, i in enumerate(IDS):
        row = doc["frames"][i]
        prep = doc["preparations"][str(i)]
        c = center[i]
        lock = np.floor((c-.020)*200 + 1e-8)/200
        assert abs(lock-prep["native_lock_s"]) < 1e-9
        due = max(t[0], lock)
        while k < len(t) and t[k] <= due + 1e-9:
            head.telemetry(t[k],imu[k,:3],imu[k,3:],joint[k,:12],joint[k,12:],stance[k])
            k += 1
        ms = row["exposure_ms"]
        pose = head.motion.predict(c, lock, "S_joint")
        maps = maps_for(head,pose,ms)
        head.plan[i] = dict(exposure_ms=ms)
        recorded = (publish[i]-host[np.searchsorted(tick,stamp[i]-1e-9)])*1000
        hist_restore = (enhanced[i]-raw[i])*1000
        assert row["frame_id"] == i and row["enhanced_sha"] == row["consumer_rgb_sha256"]
        assert sha(rgb[slot]) == row["raw_sha"]
        info = dict(case=case.name, arm=ident["arm"], frame=int(i), shutter_ms=int(ms),
                    raw_sha=row["raw_sha"], target_sha=row["enhanced_sha"], have_motion_maps=maps is not None,
                    live_publish_ms=float(recorded), live_restore_ms=float(hist_restore),
                    live_publish_without_restore_ms=float(recorded-hist_restore))
        records.append(dict(info=info,head=head,maps=maps,job=dict(index=i,center=c,raw=rgb[slot],cutoff=c+ms/2000)))
    return records


def run_method(probe, mode):
    h = probe["head"]
    job = probe["job"]
    h.maps[job["index"]] = probe["maps"]
    photon_servo.filter_rgb = IMPLEMENTATION[mode]
    start = time.perf_counter_ns()
    result = h.restored_image(job, None)
    elapsed = (time.perf_counter_ns()-start)/1.e6
    return result,elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert ctypes.CDLL(None).fegetround() == 0  # glibc FE_TONEAREST on this CPU
    assert np.array_equal(np.rint([.5,1.5,2.5,3.5]), [0.,2.,2.,4.])
    cv2.setNumThreads(1)
    seeds = [("north-star-phase-edge-transfer-v1","*-S0-stop",12),
             ("north-star-early-phase-live-v1","*-Pm6-stop",2)]
    probes=[]
    with tempfile.TemporaryDirectory() as tmp:
        for run, pattern, count in seeds:
            paths=sorted((RUNS/run/"cases").glob(pattern))
            assert len(paths) == count
            for p in paths:
                probes.extend(load_case(p,tmp))
    assert len(probes)==56
    original=photon_servo.filter_rgb
    assert original is filter_rgb
    prepared = {}
    for ix, p in enumerate(probes):
        info = p["info"]
        blank = p["job"]["raw"]
        ms = info["shutter_ms"]
        expected = filter_rgb(blank,1000,ms)
        results={}
        for m, transform in IMPLEMENTATION.items():
            clean=transform(blank,1000,ms)
            output,_=run_method(p,m)
            results[m]=dict(wiener_diff=int(np.count_nonzero(expected!=clean)),hash=sha(output),
                            matches_motor_rgb=sha(output)==info["target_sha"])
        assert results["published"]["matches_motor_rgb"], info
        prepared[ix]=dict(**info,checks=results)
    valid=[m for m in MODES if all(x["checks"][m]["wiener_diff"]==0 and x["checks"][m]["matches_motor_rgb"] for x in prepared.values())]
    assert "published" in valid
    for m in valid:
        for p in probes:
            run_method(p,m)
    order=np.random.default_rng(2026112604)
    numbers=defaultdict(list)
    paired=defaultdict(list)
    path=out/"timings.csv"
    with path.open("w") as f:
        writer=csv.writer(f);writer.writerow(("repeat","position","case","frame","method","wall_ms"))
        for rep in range(REPEATS):
            for ix in order.permutation(len(probes)):
                p=probes[ix]
                first=(int(ix)+rep)%len(valid)
                methods=valid[first:]+valid[:first]
                obs={}
                for pos, m in enumerate(methods):
                    output,ms=run_method(p,m)
                    obs[m]=ms
                    numbers[m].append(ms)
                    writer.writerow((rep,pos,p["info"]["case"],p["info"]["frame"],m,ms))
                    assert sha(output)==p["info"]["target_sha"]
                for m in valid:
                    paired[m].append(obs["published"]-obs[m])
    photon_servo.filter_rgb=original
    metrics=dict(baseline=qs(numbers["published"]),by_method={m:qs(v) for m,v in numbers.items()},
                 paired_ms_saved={m:qs(v) for m,v in paired.items()},
                 historical={key:qs([p["info"][key] for p in probes]) for key in ["live_publish_ms","live_restore_ms","live_publish_without_restore_ms"]},
                 hypothetical_no_restore_within_6ms=sum(p["info"]["live_publish_without_restore_ms"]<=6 for p in probes))
    (out/"inputs.sha256").write_text("".join(f"{value}  {key}\n" for key,value in sorted(INPUTS.items())))
    save_json(out, "results.json",dict(implementation="canonical PhotonServo.restored_image with alternative filter_rgb",size=[384,216],
              exact_methods=valid,probes=prepared,settings=dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
              cv_threads=cv2.getNumThreads(),platform=platform.platform(),numpy=np.__version__,opencv=cv2.__version__,
              rounds=REPEATS,frames=len(probes),all_timed_outputs_checked=sum(len(v) for v in numbers.values())),
              metrics=metrics))
    print(json.dumps(metrics,indent=1))


if __name__ == "__main__":
    main()
