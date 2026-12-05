import json,random
from pathlib import Path
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
d=read(H.parent/'north-star-wide-adc-servo-integration-dev-v1/design.json');known=[dict(s) for s in d['clips'] if s['clip_id'] in ['anticipate-01','anticipate-04']]
for s in known:s.update(before=1000,after=1000,switch_s=1.0,split='known-two-loss-DEV')
rng=random.Random(315803541);new=[]
for i in range(4):
 s=dict(known[i%2]);world_seed=rng.randrange(2**30);w=random.Random(world_seed)
 s.update(clip_id=f'modality-prospective-{i+1:02}',seed=rng.randrange(10**8,10**9),scene_seed=rng.randrange(10**8,10**9),world_seed=world_seed,
 initial_pose=dict(x=rng.uniform(-.12,-.05),y=rng.uniform(-.035,.035),yaw=rng.uniform(-.025,.025)),offsets=[0]+[w.uniform(-.48,.48) for _ in range(4)],split='conditional-prospective');new.append(s)
arms=['RJ','RS','RSJ'];a=[[s['clip_id'],k] for s in known for k in arms];b=[[s['clip_id'],k] for s in new for k in arms];rng.shuffle(a);rng.shuffle(b)
d.update(arms=arms,clips=known+new,pilot=a,prospective=b,assignments=a+b,conditions='fixed 1000 electrons at 8 ms, original continuously orange target, zero phase',gate=dict(net_advantage_frames=4,min_vs_full=-2,min_per_route=0,motor_age_ms=1000/30))
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
