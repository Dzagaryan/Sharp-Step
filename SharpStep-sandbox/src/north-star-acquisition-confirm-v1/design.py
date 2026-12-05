"""Independent 12-state replication. Randomize timing blocks and balance the paired order."""
from pathlib import Path
import json
import random

root = Path(__file__).resolve().parent
template = json.loads((root.parent / "north-star-phase-edge-transfer-v1/design.json").read_text())
n = 12
rng = random.Random(194520683)
speeds = [.34,.42,.50,.58]*3
turns = ["left"]*6 + ["right"]*6
phases = list(range(n))
frames = [52,53,54,55,56,57]*2
for vec in (speeds,turns,phases,frames): rng.shuffle(vec)
clips, assignments = [], []
for i in range(n):
    name = f"acquisition-confirm-{i+1:02d}"
    scene_seed = 325981447 + 367*i
    motion_seed = 324919033 + 277*i
    phase_ms = 1000/30*((phases[i]+.5)/n-.5)
    signal = (frames[i]+.5)/30 + phase_ms/1000
    speed = speeds[i]
    clips.append(dict(clip_id=name,seed=motion_seed,scene_seed=scene_seed,surface="flat",
        split="prospective-common-acquisition",trajectory_group_id=name,speed=speed,signal_s=signal,
        nominal_cue_frame=frames[i],cue_offset_from_zero_phase_ms=phase_ms,phase_bin=phases[i],
        initial_pose=dict(x=-1.66+rng.uniform(-.04,.04),y=rng.uniform(-.04,.04),yaw=rng.uniform(-.05,.05)),
        profile="Common commanded turn; independent world STOP phase or green control",
        command_waypoints=[[-2.,0.,0.,0.],[-1.7,0.,0.,0.],[-.85,speed,0.,0.],[3.48,speed,0.,0.]]))
    assignments.append([name,turns[i]])
arms = ["Sm6","Pm6","Sm6x","Pm6x"]
blocks = []
brng = random.Random(299410691)
for arm in ("Sm6","Pm6"):
    for color in ("stop","go"):
        starts = ["base"]*6 + ["fast"]*6
        brng.shuffle(starts)
        for i,(route,branch) in enumerate(assignments):
            variants = [arm,arm+"x"] if starts[i]=="base" else [arm+"x",arm]
            blocks.append([[route,branch,v,color] for v in variants])
brng.shuffle(blocks)
order = [row for pair in blocks for row in pair]
cal = [[*a, dose] for a in assignments for dose in template["calibration_doses_ms"]]
random.Random(440390171).shuffle(cal)
assert len(cal)==144 and len(order)==len(set(map(tuple,order)))==96
d = dict(template,clips=clips,assignments=assignments,arms=arms,camera_phase_s={a:-.006 for a in arms},
         order=order,timing_blocks=blocks,calibration=cal,calibration_source="self",development_anchor=None)
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
