import json
import random
from pathlib import Path
root=Path(__file__).resolve().parent
old=json.loads((root.parent/'north-star-native-full-proprioception-dev-v1/design.json').read_text())
d={k:v for k,v in old.items() if k not in ('main_order','verification_repeats','assignments','clips','arms','ordering_seed','anchor_arm')}
rng=random.Random(968192341)
known=old['clips']
new=[]
for i in range(2):
    r=known[i].copy()
    world_seed=rng.randrange(2**30)
    w=random.Random(world_seed)
    r.update(clip_id=f'centroid-prospect-{i+1:02}',seed=rng.randrange(10**8,10**9),scene_seed=rng.randrange(10**8,10**9),
             world_seed=world_seed,initial_pose=dict(x=rng.uniform(-.12,-.05),y=rng.uniform(-.035,.035),yaw=rng.uniform(-.025,.025)),
             offsets=[0]+[w.uniform(-.48,.48) for _ in range(4)],split='new-prospective')
    new.append(r)
arms=['hold','linear'];pairing=[]
for cohort in (known,new):
    rows=[[r['clip_id'],a] for r in cohort for a in arms];rng.shuffle(rows);pairing.extend(rows)
d.update(clips=known+new,arms=arms,assignments=pairing,order_seed=968192341)
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
