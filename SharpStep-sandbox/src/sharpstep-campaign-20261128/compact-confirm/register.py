"""Freeze the complete balanced native route schedule without opening any new images."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
template=json.loads((HERE.parent/"rgb-confirm/design.json").read_text())
profiles=("straight","accelerate_brake","turn","lateral","changing_speed")
surfaces=("flat","wave","uneven")
clips=[]
for i in range(810):
    seed=93180001+i
    rng=np.random.default_rng(seed)
    speed,slow=rng.uniform(.32,.49),rng.uniform(.18,.30)
    yaw=rng.choice([-1,1])*rng.uniform(.22,.5)
    shift=rng.uniform(1.,1.5)
    profile=profiles[i%5]
    motion={
        "straight":[[-2,speed,0,0],[5,speed,0,0]],
        "accelerate_brake":[[-2,0,0,0],[.4,0,0,0],[1,speed,0,0],[3.5,speed,0,0],[4.15,0,0,0],[5,0,0,0]],
        "turn":[[-2,speed,0,0],[shift,speed,0,0],[shift+.3,speed,0,yaw],[3.8,speed,0,yaw],[4.15,speed,0,0],[5,speed,0,0]],
        "lateral":[[-2,slow,0,0],[shift,slow,0,0],[shift+.4,slow,np.sign(yaw)*.18,0],[3.7,slow,np.sign(yaw)*.18,0],[4.15,slow,0,0],[5,slow,0,0]],
        "changing_speed":[[-2,slow,0,0],[shift,slow,0,0],[shift+.55,speed,0,0],[3.3,speed,0,0],[4,slow,0,0],[5,slow,0,0]]
    }[profile]
    pose={k:round(rng.uniform(-a,a),5) for k,a in (("x",.30),("y",.30),("yaw",.20))}
    clips.append(dict(clip_id=f"{i+1:03}",seed=seed,scene_seed=seed+1000000,
                      trajectory_group_id=f"compact-native-{seed}",initial_pose=pose,
                      surface=surfaces[i%3],split="confirmation",profile=profile,
                      command_waypoints=np.round(motion,5).tolist()))
design=dict(template,clips=clips,frame_ids=list(range(7,150,15)),looks=[90,300,810])
for i in range(0,len(clips),15):
    assert len({(c["surface"],c["profile"]) for c in clips[i:i+15]})==15
content=json.dumps(design,indent=2,allow_nan=False)+"\n"
out=HERE/"design.json"
if out.exists() and out.read_text()!=content:
    raise RuntimeError("Inconsistent frozen design")
out.write_text(content)
