import json,random
from pathlib import Path
root=Path(__file__).resolve().parent
old=json.loads((root.parent/'north-star-visual-correction-deadline-dev-v1/design.json').read_text())
physical_rng=random.Random(45012867)
frame_rng=random.Random(72215493)
schedule_rng=random.Random(66910532)
order_rng=random.Random(83506078)
clips=[]
for i in range(1,7):
    probe=frame_rng.randrange(60)
    seed=schedule_rng.randrange(2**31);g=random.Random(seed)
    sign=g.choice(('L','R'));series=[sign]
    for _ in range(71):
        if g.random()>=.6:sign='R' if sign=='L' else 'L'
        series.append(sign)
    clips.append(dict(clip_id=f'cue-flow-{i:02}',seed=physical_rng.randrange(10000,900000000),scene_seed=physical_rng.randrange(10000,900000000),
        probe=probe,stream_seed=seed,stream=''.join(series),split='prospective-continuous-control',surface='flat',
        initial_pose=dict(x=physical_rng.uniform(-.12,-.05),y=physical_rng.uniform(-.035,.035),yaw=physical_rng.uniform(-.025,.025)),
        command_waypoints=[[-2,0,0,0],[-1.6,0,0,0],[-.4,.12,0,0],[2.4,.12,0,0]],profile='Independent Markov visible L/R target flags on every 30 Hz frame'))
jobs=[[s['clip_id'],a] for s in clips for a in ('base','lag1','lag2','omit')];order_rng.shuffle(jobs)
d={k:v for k,v in old.items() if k not in ('clips','assignments','duration_s','frames')}
d.update(duration_s=2.4,frames=72,assigned_centers=60,stream_self_probability=.60,clips=clips,assignments=jobs,
         rng_seeds={'physics':45012867,'frame':72215493,'stream':66910532,'run_order':83506078})
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
