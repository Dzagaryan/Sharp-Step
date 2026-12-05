"""Five new positions and five fixed phase/control assignments, independent of measured outputs."""
import json
from pathlib import Path
from random import Random
ROOT=Path(__file__).resolve().parent
old=json.loads((ROOT.parent/"north-star-visual-stop-dev-v1/design.json").read_text())
d={k:v for k,v in old.items() if k not in ("clips","order","doses_ms")}
arms=["standardstop","mixturestop","standardgo","mixturego","idealstop"]
specs=[(19354027,19553951,-1.713,.012,-.005,45,1),(19354037,19553963,-1.687,-.018,.009,43,4),(19354057,19553987,-1.726,.002,.006,47,12),(19354091,19553999,-1.695,.027,-.011,40,20),(19354109,19554007,-1.705,-.009,.003,44,24)]
clips=[]
for i,(seed,scene,x,y,yaw,f,n) in enumerate(specs):
    ident=f'mix-{i+1:02d}';center=(f+.5)/30
    signal=center+.004-n*.008/24 if n<24 else center-.013
    clips.append(dict(clip_id=ident,seed=seed,scene_seed=scene,surface="flat",split="independent-mixture-engineering-check",
      initial_pose=dict(x=x,y=y,yaw=yaw),trajectory_group_id=ident,signal_s=signal,phase_frame=f,assigned_red_subframes=n,
      command_waypoints=old["clips"][0]["command_waypoints"],profile="0.68 m/s flat walk, one registered switch or fixed GO"))
order=[[s["clip_id"],a] for s in clips for a in arms]
Random(19354013).shuffle(order)
d.update(clips=clips,arms=arms,doses_ms={a:0 for a in arms},order=order)
(ROOT/"design.json").write_text(json.dumps(d,indent=2)+"\n")
