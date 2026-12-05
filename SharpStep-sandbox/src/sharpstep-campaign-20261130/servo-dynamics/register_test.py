from pathlib import Path
import json
import numpy as np
from series import HERE,BASE,OLD

chosen=json.loads((HERE/"dev/selection.json").read_text())["chosen"]
source=json.loads((OLD/"design.json").read_text())
arms=sorted(set(list(chosen.values())+[k+"-24-0" for k in BASE]))
assert len(arms)==6
rows=[]
for i,s in enumerate(source["clips"]):
    seed=98767001+i
    rng=np.random.default_rng(seed)
    nom=s["split"]=="nominal"
    light=[1.,1.,1.] if nom else (rng.uniform(.82,1.12)*rng.uniform(.91,1.09,size=3)).tolist()
    key=f"gain-{i+1:03d}"
    pose={k:float(rng.uniform(-a,a)) for k,a in (("x",.07 if nom else .10),("y",.07 if nom else .10),
        ("yaw",.12 if nom else .24))}
    rows.append(dict(s,seed=seed,scene_seed=seed+1000000,clip_id=key,trajectory_group_id=key,initial_pose=pose,camera_response=light))
seeds={s["seed"] for s in rows}
for path in HERE.parents[1].rglob("design.json"):
    if HERE in path.parents:
        continue
    try:
        other=json.loads(path.read_text())
    except (ValueError,UnicodeError):
        continue
    if isinstance(other,dict):
        assert seeds.isdisjoint(s.get("seed") for s in other.get("clips",[]) if isinstance(s,dict)),path
source.update(clips=rows,arms=arms)
path=HERE/"test/design.json"
path.parent.mkdir(exist_ok=True)
content=json.dumps(source,indent=1)+"\n"
assert not path.exists() or path.read_text()==content
path.write_text(content)
