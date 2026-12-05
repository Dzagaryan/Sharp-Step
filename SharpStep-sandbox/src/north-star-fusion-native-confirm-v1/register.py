"""Состояния ранее объявленного распределения Go2, без предварительного наблюдения."""
import json,random
from pathlib import Path
H=Path(__file__).resolve().parent
src=H.parent/'north-star-affine-native-point-dev-v1'
d=json.loads((src/'design.json').read_text())
base=d['clips'][0]
rng=random.Random(5486260301);shuffle=random.Random(5486260302)
clips=[];arms=['ready-lk','ready-affine','ready-fusion'];rows=[]
for i in range(1,13):
    rid=f'fusion-confirm-{i:02}'
    ws=rng.randrange(100000000,1000000000);s=random.Random(ws)
    c=dict(base,clip_id=rid,route=rid,seed=rng.randrange(100000000,1000000000),
           scene_seed=rng.randrange(100000000,1000000000),world_seed=ws,
           initial_pose=dict(x=rng.uniform(-.12,-.05),y=rng.uniform(-.035,.035),yaw=rng.uniform(-.025,.025)),
           offsets=[0.]+[s.uniform(-.48,.48) for _ in range(4)],split='prospective',repeat=False)
    clips.append(c);rows.extend([[rid,a] for a in arms])
shuffle.shuffle(rows)
c=dict(clips[0],clip_id=clips[0]['clip_id']+'-repeat',repeat=True)
clips.append(c);reps=[[c['clip_id'],a] for a in arms];shuffle.shuffle(reps)
d.update(clips=clips,arms=arms,assignments=rows+reps,state_seed=5486260301,order_seed=5486260302,bootstrap_seed=5486260303)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
