"""Independent counterbalanced simulation panel for the fixed camera-plus-detector package."""
from pathlib import Path
import json
import random

root=Path(__file__).resolve().parent
template=json.loads((root.parent/"north-star-window-live-v1/design.json").read_text())
n=12
rng=random.Random(25911837)
phases=list(range(n)); rng.shuffle(phases)
speeds=[.34,.42,.50,.58]*3; rng.shuffle(speeds)
turns=["left"]*4+["right"]*8; rng.shuffle(turns)
frames=[52,53,54,55,56,57]*2; rng.shuffle(frames)
clips=[];assignments=[]
for i in range(n):
    speed=speeds[i];fid=frames[i]
    phase_ms=1000/30*((phases[i]+.5)/n-.5)
    signal=(fid+.5)/30+phase_ms/1000
    name=f"package-transfer-{i+1:02d}"
    clips.append(dict(clip_id=name,seed=219605171+239*i,scene_seed=224311153+337*i,surface="flat",
        split="prospective-package-transfer",trajectory_group_id=name,
        initial_pose=dict(x=-1.66+rng.uniform(-.04,.04),y=rng.uniform(-.04,.04),yaw=rng.uniform(-.05,.05)),
        profile="Stable forward request with preannounced turn, exogenous signal phase",
        speed=speed,signal_s=signal,nominal_cue_frame=fid,cue_offset_from_zero_phase_ms=phase_ms,phase_bin=phases[i],
        command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]]))
    assignments.append([name,turns[i]])
arms=["S0","E6"]
order=[[*case,a,k] for case in assignments for a in arms for k in ("stop","go")]
cal=[[*case,dose] for case in assignments for dose in template["calibration_doses_ms"]]
random.Random(13833863).shuffle(order);random.Random(13833864).shuffle(cal)
rules=dict(template,clips=clips,assignments=assignments,arms=arms,order=order,calibration=cal,
           camera_phase_s={"S0":0.,"E6":.006},development_anchor=None,calibration_source="self")
(root/"design.json").write_text(json.dumps(rules,indent=2)+"\n")
