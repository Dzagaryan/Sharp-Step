"""A new stratified draw from the previously registered acquisition-confirm distribution."""
import json,random
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-chroma-exact-live-dev-v1/design.json").read_text())
rng=random.Random(972105139)
n=12
speeds=[.34,.42,.50,.58]*3
turns=["left"]*6+["right"]*6
phases=list(range(n));frames=[52,53,54,55,56,57]*2
for vec in speeds,turns,phases,frames:rng.shuffle(vec)
clips=[];assignments=[]
for i in range(n):
    name=f"chroma-confirm-{i+1:02d}"
    phase_ms=1000/30*((phases[i]+.5)/n-.5);signal=(frames[i]+.5)/30+phase_ms/1000
    speed=speeds[i]
    clips.append(dict(clip_id=name,seed=718301271+277*i,scene_seed=715113109+367*i,
        surface="flat",split="prospective-independent-chroma",trajectory_group_id=name,speed=speed,signal_s=signal,
        nominal_cue_frame=frames[i],cue_offset_from_zero_phase_ms=phase_ms,phase_bin=phases[i],
        initial_pose=dict(x=-1.66+rng.uniform(-.04,.04),y=rng.uniform(-.04,.04),yaw=rng.uniform(-.05,.05)),
        profile="Common commanded turn; independent world STOP phase or green control",
        command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]]))
    assignments.append([name,turns[i]])
arms=["R8x","CX8x"];blocks=[];by=random.Random(128745091)
for kind in ("stop","go"):
    first=[0]*6+[1]*6;by.shuffle(first)
    for (name,turn),ix in zip(assignments,first,strict=True):
        blocks.append([[name,turn,arms[j],kind] for j in (ix,1-ix)])
by.shuffle(blocks)
cal=[[*a,dose] for a in assignments for dose in d["calibration_doses_ms"]]
random.Random(672401993).shuffle(cal)
d.update(clips=clips,assignments=assignments,arms=arms,post={"R8x":"RAW","CX8x":"CX"},exposure_ms={k:8 for k in arms},
    camera_phase_s={k:-.006 for k in arms},raw_arms=["R8x"],adaptive=[],contrasts=[arms],
    order=[row for pair in blocks for row in pair],timing_blocks=blocks,calibration=cal,
    calibration_source=root.name,development_anchor=None,bootstrap_seed=90837461,bootstrap_n=20000,
    directed_tests=8,alpha=.05,min_quality_db=0,quality_target_db=.5,max_age_loss_ms=1,max_age_ms=1000/30)
assert len(cal)==144 and len(d["order"])==48
prior=json.loads((root.parent/"north-star-acquisition-confirm-v1/design.json").read_text())
for key in ("seed","scene_seed"):
    assert not {r[key] for r in clips}&{r[key] for r in prior["clips"]}
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
