"""Replay the immutable publish-after-classification path on the original finisher CPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from optimized import FastMixtureDetector
from mixture import MixtureDetector
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent
LIVE=RUNS/"north-star-visual-stop-mixture-live-v1";NATIVE=RUNS/"north-star-visual-stop-dev-v1"
sys.path.insert(0,str(NATIVE))
from optical import LampWorld,to_uint8
from native import sha

def read(p):return json.loads(p.read_text())

def load(x):
    case=LIVE/"cases"/x["case"];i=x["frame"];spec=next(q for q in read(LIVE/"design.json")["clips"] if q["clip_id"]==x["seed"])
    with np.load(case/"physics/trajectory.npz") as z:
        ticks=z["time_s"];p=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0]
    with np.load(case/"vision/camera.npz") as z:
        raw=z["raw_rgb"][i];enh=z["enhanced_rgb"];rgb=enh[i].copy()
    c=(i+.5)/30;times=c+((np.arange(24)+.5)/24-.5)*.008
    xyz=np.column_stack([np.interp(times,ticks,y) for y in p.T]);r=Slerp(ticks,Rotation.from_quat(q[:,[1,2,3,0]]))(times).as_matrix()
    mode="stop" if x["case"].endswith("stop") else "go"
    linear,_,_=LampWorld(spec["scene_seed"],mode,spec["signal_s"]).acquire(times,xyz,r)
    actual=read(case/"vision/camera.json")["frames"][i]
    assert sha(to_uint8(linear))==actual["clean_sha"] and sha(raw)==actual["raw_sha"] and sha(rgb)==actual["enhanced_sha"]
    state=MixtureDetector()
    for frame in enh[:i]:state(frame)
    return dict(case=x["case"],i=i,raw=raw,enh=rgb,linear=linear,roi=state.track,available=-x["prior_poll_to_enhanced"],actual_cls=x["enhanced_to_decision"],actual=x["age_host"])

def execute(data,cls):
    assert os.sched_getaffinity(0)=={10}
    decoder=cls();decoder.track=data["roi"];i=data["i"];c=(i+.5)/30
    out_noise=[];out_enhanced=[]
    t=time.monotonic_ns()
    v=decoder(data["enh"]);cr=time.monotonic_ns()
    out_noise.append(data["raw"]);out_enhanced.append(data["enh"])
    row=dict(frame_id=i,center_s=c,open_s=c-.004,close_s=c+.004,complete_native_s=c+.004,
             linear_ready_wall_monotonic_s=t/1e9,raw_ready_wall_monotonic_s=t/1e9,enhanced_ready_wall_monotonic_s=t/1e9,
             decision_wall_monotonic_s=cr/1e9,raw_sha=sha(data["raw"]),enhanced_sha=sha(data["enh"]),clean_sha=sha(to_uint8(data["linear"])),
             first_delivered_native_s=None,poll_native_s=None,poll_wall_s=None,ack_native_s=None,ack_wall_s=None,ack_actor_sha256=None,first_stop_action=False,**v)
    return t,cr,row

def pct(v,p):return float(np.quantile(v,p,method="inverted_cdf"))
def main():
    assert os.sched_getaffinity(0)=={30}
    cv2.setNumThreads(1)
    source=[x for x in read(HERE/"localization.json")["late"] if x["method"]=="mixture" and x["prior_poll_to_enhanced"]<=0]
    data=[load(x) for x in source];assert len(data)==6
    outputs={};slots=[MixtureDetector,FastMixtureDetector];parts=("total","classifier","after_classifier")
    for x in data:
        outputs[x["case"],x["i"]]=[{k:[] for k in parts} for s in slots]
    with ThreadPoolExecutor(max_workers=1,initializer=lambda:os.sched_setaffinity(0,{10})) as pool:
        for rep in range(-1,64):
            for j,item in enumerate(data):
                pair=[]
                for mode in ((0,1) if (rep+j)%2==0 else (1,0)):
                    t,cr,row=pool.submit(execute,item,slots[mode]).result();received=time.monotonic_ns()
                    pair.append({k:row[k] for k in ("frame_id","decision","estimated_red_fraction","raw_sha","enhanced_sha","clean_sha")})
                    if rep>=0:
                        x=outputs[item["case"],item["i"]][mode]
                        for key,val in (("total",received-t),("classifier",cr-t),("after_classifier",received-cr)):x[key].append(val*1e-6)
                assert pair[0]==pair[1]
    rows=[]
    for item in data:
        a,b=outputs[item["case"],item["i"]]
        remaining=item["available"]
        saving=pct(np.asarray(a["classifier"])-b["classifier"],.05)
        after=pct(b["after_classifier"],.95)
        actual_upper=item["actual_cls"]-saving+after+.25
        r=dict(case=item["case"],frame=item["i"],observed_available_ms=remaining,observed_classifier_ms=item["actual_cls"],
            original_p05_total_ms=pct(a["total"],.05),original_p50_total_ms=pct(a["total"],.5),
            optimized_p95_total_ms=pct(b["total"],.95),optimized_p50_total_ms=pct(b["total"],.5),
            unchanged_after_classifier_p95_ms=after,paired_p05_classifier_saving_ms=saving,
            actual_anchored_upper_ms=actual_upper,eligible=bool(pct(a["total"],.05)>remaining and pct(b["total"],.95)+.25<=remaining and actual_upper<=remaining))
        rows.append(r)
    out=dict(repeats_per_case=64,source_host_cpu=10,consumer_cpu=30,evaluated=rows,eligible=[r["case"]+"/"+str(r["frame"]) for r in rows if r["eligible"]])
    (HERE/"publication.json").write_text(json.dumps(out,indent=2)+"\n")
    for r in rows:print(r["case"],r["frame"],round(r["observed_available_ms"],3),round(r["original_p05_total_ms"],3),round(r["optimized_p95_total_ms"],3),round(r["actual_anchored_upper_ms"],3),r["eligible"])
if __name__=="__main__":main()
