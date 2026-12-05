"""Assign previously unused scenes and balance closed-loop processing order."""
import itertools
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
old=here.parents[1]/"sharpstep-campaign-20261128/compact-live"
template=json.loads((old/"design.json").read_text())
cases={(row["surface"],row["clip_id"][-1]):row for row in template["clips"]}
arms=list(itertools.permutations(("hold","visual","gyro_visual")))
clips=[]; order=[]
for i in range(36):
    surface=("flat","wave","uneven")[i%3]
    profile=("A","B")[(i//3)%2]
    seed=94510001+i
    rng=np.random.default_rng(seed)
    key=f"point-{i+1:02}"
    spec=dict(cases[surface,profile],clip_id=key,trajectory_group_id=key,seed=seed,scene_seed=seed+1000000,
              split="independent-pointing",profile=profile,
              initial_pose={k:float(rng.uniform(-a,a)) for k,a in (("x",.07),("y",.07),("yaw",.12))})
    clips.append(spec)
    order.extend((key,mode) for mode in arms[(i%6+i//6)%6])
template.update(clips=clips,arms=["hold","visual","gyro_visual"],purpose="Confirm usable at-actuation target position")
for name,content in [("design.json",json.dumps(template,indent=2)+"\n"),
                     ("order.tsv","".join(f"{k}\t{v}\n" for k,v in order))]:
    p=here/name
    if p.exists() and p.read_text()!=content:raise RuntimeError(f"Changed existing registration: {name}")
    p.write_text(content)
