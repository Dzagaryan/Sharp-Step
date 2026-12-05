"""Фиксируем первичную дозовую сетку и независимые подтверждающие пробы."""
import json, random
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parent/'north-star-moving-target-deadline-dev-v1'
d=json.loads((old/'design.json').read_text())
cal=json.loads((old/'calibration-design.json').read_text())['clips'][0]
cal=dict(cal,probe=8)
rr=random.Random(73624122);fr=random.Random(38164057);wr=random.Random(93742642);order=random.Random(86241009)
fresh=[]
for i in range(3):
    seed=wr.randrange(2**31);g=random.Random(seed)
    fresh.append(dict(d['clips'][0],clip_id=f'gap-new-{i+1:02}',seed=rr.randrange(10000,900000000),scene_seed=rr.randrange(10000,900000000),
      initial_pose=dict(x=rr.uniform(-.12,-.05),y=rr.uniform(-.035,.035),yaw=rr.uniform(-.025,.025)),world_seed=seed,
      offsets=[0.]+[g.uniform(-.48,.48) for _ in range(4)],probe=fr.randrange(60),split='independent-gap-confirmation'))
primary=[[r['clip_id'],a] for r in d['clips'] for a in ('gap2','gap4','gap8')]
positive=[[cal['clip_id'],'gap24']]
confirm=[[r['clip_id'],a] for r in fresh for a in ('base','omit','gap2','gap4','gap8')]
order.shuffle(primary);order.shuffle(confirm)
d.update(clips=d['clips']+[cal]+fresh,assignments=positive+primary+confirm,experimental_stages=dict(core=positive+primary,confirm=confirm),
  confirmation_seeds=dict(physics=73624122,frame=38164057,world=93742642,order=86241009))
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
