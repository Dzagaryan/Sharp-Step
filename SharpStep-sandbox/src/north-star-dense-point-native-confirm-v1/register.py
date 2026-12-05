"""Фиксирует перспективный дизайн до открытия новых изображений."""
import json,random
from pathlib import Path
H=Path(__file__).resolve().parent
src=H.parent/'north-star-affine-native-point-dev-v1'
d=json.loads((src/'design.json').read_text())
base=d['clips'][0]
rng=random.Random(6512348121);shuffle=random.Random(6512348122)
clips=[];arms=['ready-'+alg+'_'+track for alg in ('old','new') for track in ('lk','affine')];rows=[]
for i in range(1,7):
    rid=f'dense-confirm-{i:02}';ws=rng.randrange(100000000,1000000000);s=random.Random(ws)
    clips.append(dict(base,clip_id=rid,route=rid,seed=rng.randrange(100000000,1000000000),scene_seed=rng.randrange(100000000,1000000000),world_seed=ws,initial_pose=dict(x=rng.uniform(-.12,-.05),y=rng.uniform(-.035,.035),yaw=rng.uniform(-.025,.025)),offsets=[0.]+[s.uniform(-.48,.48) for _ in range(4)],split='prospective',repeat=False))
    rows.extend([[rid,a] for a in arms])
shuffle.shuffle(rows)
d.update(clips=clips,arms=arms,assignments=rows,state_seed=6512348121,order_seed=6512348122,bootstrap_seed=6512348123,cone_deg=8.0)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
