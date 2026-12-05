from pathlib import Path
import json,random
r=Path(__file__).resolve().parent
assert json.loads((r/'calibration-results.json').read_text())['conditions_pass']
d=json.loads((r/'calibration-design.json').read_text());clips=[]
state=random.Random(76420152);frames=random.Random(22913867);world=random.Random(59643170);order=random.Random(93075626)
for i in range(1,7):
    gseed=world.randrange(2**31);g=random.Random(gseed);offsets=[0.]+[g.uniform(-.48,.48) for _ in range(4)]
    clips.append(dict(d['clips'][0],clip_id=f'moving-{i:02}',seed=state.randrange(10000,900000000),scene_seed=state.randrange(10000,900000000),
        initial_pose=dict(x=state.uniform(-.12,-.05),y=state.uniform(-.035,.035),yaw=state.uniform(-.025,.025)),world_seed=gseed,offsets=offsets,
        probe=frames.randrange(60),profile='Independent smooth motion, single spatial target',split='moving-world-development'))
jobs=[[z['clip_id'],a] for z in clips for a in ('base','lag1','lag2','omit')];order.shuffle(jobs)
d.update(clips=clips,assignments=jobs,assigned_frames=60,rng_seeds=dict(physics=76420152,frame=22913867,world=59643170,order=93075626))
(r/'design.json').write_text(json.dumps(d,indent=2)+'\n')
