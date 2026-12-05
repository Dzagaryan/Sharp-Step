import json,random
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parent/'north-star-moving-target-wide-dev-v1'
d=json.loads((old/'design.json').read_text())
state=random.Random(76099031);world=random.Random(79301518);order=random.Random(50178007)
clips=[]
for i in range(6):
    seed=world.randrange(2**31);g=random.Random(seed)
    clips.append(dict(d['clips'][i],clip_id=f'anticipate-{i+1:02}',seed=state.randrange(10000,900000000),scene_seed=state.randrange(10000,900000000),
         initial_pose=dict(x=state.uniform(-.12,-.05),y=state.uniform(-.035,.035),yaw=state.uniform(-.025,.025)),
         world_seed=seed,offsets=[0]+[g.uniform(-.48,.48) for _ in range(4)],probe=-1,split='prospective-fixed-policy-dev'))
jobs=[[s['clip_id'],a] for s in clips for a in ('base','S','C')];order.shuffle(jobs)
d.update(clips=clips,assignments=jobs,verification_repeats=[['anticipate-01','C']],rng_seeds=dict(physics=76099031,world=79301518,order=50178007))
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
