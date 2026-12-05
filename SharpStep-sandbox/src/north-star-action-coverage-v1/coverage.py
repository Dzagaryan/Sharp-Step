"""Test whether removing consecutive sensorimotor images can first alter an actual motor input."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "north-star-collider-scene-dev-v1"
OLD = ROOT.parent / "north-star-frame-deadline-dev-v1"
GAPS = (1, 2, 4, 8)
def read(path):
    return json.loads(path.read_text())

def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def longest(sequence, category):
    return max((sum(1 for _ in g) for k,g in itertools.groupby(sequence) if k==category),default=0)

def score(route,arm,design,writer):
    spec=next(s for s in design["clips"] if s["clip_id"]==route)
    assert all(x[-1]==0 for x in spec["command_waypoints"]) and not spec.get("heading_target")
    folder=SOURCE/"cases"/(route+"-"+arm)
    vision=folder/"vision"
    ctrl=read(vision/"controller.json")
    frame=ctrl["rows"]
    ledger=read(vision/"async-delivery.json")
    ticks=np.asarray(read(vision/"task-yaw.json")["rows"])
    rule=design["challenge"]
    assert len(frame)==len(ledger)==900
    with np.load(vision/"all-actor-applications.npz") as a,np.load(folder/"physics/trajectory.npz") as z:
        at=a["applied_sim_s"]
        actor=a["raw_actor_12"]
        cmd=z["body_command_m_s_rad_s"][0,np.searchsorted(z["body_command_policy_use_s"],at-1e-9)]
    assert actor.shape==(1520,12) and np.isfinite(actor).all()
    np.testing.assert_allclose(at,np.arange(len(at))/50,atol=1e-8,rtol=0)
    np.testing.assert_allclose(ticks[:,0],np.arange(len(ticks))/50,atol=1e-8,rtol=0)
    with np.load(vision/"photon-rgb.npz") as src:
        images=src["enhanced_rgb"]
        assert images.shape==(900,216,384,3)
        for i,(entry,delivered) in enumerate(zip(frame,ledger,strict=True)):
            assert i==entry["frame_id"]==delivered["frame_id"] and fingerprint(images[i])==delivered["rgb_sha256"]
    used={x["frame_id"] for x in ctrl["applied"]}
    assert used=={i for i,r in enumerate(frame) if r["status"]=="used"}
    for app in ctrl["applied"]:
        k=round(app["t"]*50)
        assert fingerprint(actor[k])==app["action_sha256"] and abs(app["t"]-at[k])<1e-8
    frames_at=[[] for _ in ticks]
    ingress=[math.ceil(r["output_s"]*50-1e-8) for r in frame]
    assert ingress==sorted(ingress)
    for i,k in enumerate(ingress):
        frames_at[k].append(i)
    requests=[0.0 if r["target_u_px"] is None else float(np.clip(-2.4*(r["target_u_px"]-250)/276,-.7,.7)) for r in frame]
    off=np.where((ticks[:,0]+1e-9>=rule["turn_start_s"])&(ticks[:,0]<rule["turn_return_s"]-1e-9),rule["yaw_offset_rad_s"],
                 np.where((ticks[:,0]+1e-9>=rule["turn_return_s"])&(ticks[:,0]<rule["end_s"]-1e-9),-rule["yaw_offset_rad_s"],0.))
    np.testing.assert_allclose(off,ticks[:,2],atol=1e-9)
    bound=rule["max_abs_command_rad_s"]
    def motor_yaw(value,k):
        return np.float32(max(-bound,min(bound,value+off[k])))
    previous=np.empty(len(ticks))
    last=0.
    for k,slot in enumerate(frames_at):
        previous[k]=last
        if slot:
            last=requests[slot[-1]]
        assert abs(last-ticks[k,1])<1e-9 and abs(motor_yaw(last,k)-ticks[k,3])<1e-6
        if k<len(cmd):
            assert motor_yaw(last,k).tobytes()==cmd[k,2].tobytes()

    old=read(OLD/"all-assigned.json")["frame"] if route=="collider-02" and arm=="motion_s-photon_s" else {}
    conditions={}
    for gap in GAPS:
        diffs=[]
        for first in range(len(frame)-gap+1):
            last_removed=first+gap-1
            k0=ingress[first]
            counter=previous[k0]
            changed=None
            for k in range(k0,len(at)):
                arrivals=[v for v in frames_at[k] if not first<=v<=last_removed]
                if arrivals:
                    counter=requests[arrivals[-1]]
                if motor_yaw(counter,k)!=cmd[k,2]:
                    changed=k
                    break
                if arrivals and arrivals[-1]>last_removed:
                    break
            if old and gap==1:
                assert changed==old[str(first)]["first_changed_tick"]
            if changed is not None:
                diffs.append(changed-k0)
            writer.writerow([route,arm,first,gap,k0,changed if changed is not None else "",frame[first]["status"]])
        n=len(frame)-gap+1
        conditions[gap]=dict(windows=n,potential=len(diffs),unchanged=n-len(diffs),first_change_offset_ticks=dict(sorted(Counter(diffs).items())))
    statuses=[r["status"] for r in frame]
    return dict(route=route,arm=arm,planned=len(frame),used=len(used),actors=len(actor),
                lost=statuses.count("target_lost"),other=len(frame)-len(used)-statuses.count("target_lost"),
                longest_lost_frames=longest(statuses,"target_lost"),gaps=conditions)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=ROOT)
    out=ap.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    design=read(SOURCE/"design.json")
    with (out/"windows.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["route","source","first_frame","removed_frames","first_slot","first_changed_motor_tick","initial_status"])
        cases=[score(route,arm,design,writer) for route,arm in sorted(design["order"])]
    (out/"results.json").write_text(json.dumps(cases,indent=2)+"\n")
    print([(x["route"],x["arm"],x["used"],x["gaps"][1]["potential"]) for x in cases])
if __name__=="__main__":
    main()
