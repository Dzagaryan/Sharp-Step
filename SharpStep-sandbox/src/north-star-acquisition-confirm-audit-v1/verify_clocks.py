"""Recheck forward budget by simulating sampled packet readiness versus all actual consumer polls."""
import json
import math
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
source=root.parent/"north-star-acquisition-confirm-v1"
read=lambda p:json.loads(p.read_text())
design=read(source/"design.json");bounds=read(root/"clock-floor.json")
summary={}
for kind,conditions in bounds.items():
    case=[]
    for route,branch in design["assignments"]:
        base=source/"cases"/f"{route}-{branch}-Sm6x-{kind}"
        polls=read(base/"vision/poll-events.json")["ticks"]
        cam=read(base/"vision/camera.json")["frames"]
        ep=read(base/"wall-clock.json")["epoch_monotonic_s"]
        with np.load(base/"actual-actions.npz") as a,np.load(base/"wall-clock.npz") as w:
            actor=a["applied_host_monotonic_s"]-ep;at=a["applied_s"]
            t=w["native_time_s"];ht=w["observed_host_monotonic_s"]-ep
        centers=np.array([c["center_s"] for c in cam])
        close=np.array([c["close_s"] for c in cam])
        cut=np.array([x["exit_wall_s"]-ep for x in polls[:len(at)]])
        common=(np.arange(len(centers))+.5)/30
        case.append((t,ht,cut,actor,at,centers,close,common))
    for key,info in conditions.items():
        def forwards(milliseconds):
            chunks=[]
            for t,ht,cut,actors,at,centers,real_close,common in case:
                close=real_close if key=="actual_pose" else centers+.001
                if key=="short_continuous":
                    complete=close
                    release=np.interp(close,t,ht)
                else:
                    j=np.searchsorted(t,close-1e-9)
                    complete=t[j];release=ht[j]
                admissible=(at[None,:]>=complete[:,None]-1.e-9)&(cut[None,:]>=release[:,None]+milliseconds/1000)
                assert np.all(admissible.any(axis=1))
                chunks.extend((actors[np.argmax(admissible,axis=1)]-common)*1000)
            return sorted(chunks)[math.ceil(.95*len(chunks))-1]
        assert abs(forwards(0.)-info["p95_lower_ms"])<1.e-6
        budget=info["max_constant_budget_for_goal_ms"]
        if budget is None:
            assert forwards(0.)>info["target"]
        else:
            assert forwards(budget-.001)<=info["target"] and forwards(budget+.001)>info["target"]
        summary[kind+"/"+key]="passed"
(root/"clock-verification.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
