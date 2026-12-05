"""Новые независимые позы, мир и порядок определены без выбора по последствиям."""
from pathlib import Path
import copy,json,random
H=Path(__file__).resolve().parent
old=json.loads((H.parent/'north-star-actor-time-marker-native-dev-v1/design.json').read_text())
g=random.Random(821044163);order=random.Random(209185616)
oldroutes=copy.deepcopy(old['clips'][:2]);fresh=[]
for j,r in enumerate(oldroutes):
    seed=g.randrange(10**8,10**9);scene=g.randrange(10**8,10**9);world=g.randrange(2**30);w=random.Random(world)
    fresh.append(dict(r,clip_id=f'half-prospect-{j+1:02}',seed=seed,scene_seed=scene,world_seed=world,offsets=[0.]+[w.uniform(-.48,.48) for _ in range(4)],initial_pose=dict(x=g.uniform(-.12,-.05),y=g.uniform(-.035,.035),yaw=g.uniform(-.025,.025)),split='new-frozen'))
orig=oldroutes+fresh
items=[];assignments=[]
for repeat in (False,True):
    wave=[]
    for r in orig:
        item=dict(r,route=r['clip_id'],repeat=repeat,clip_id=r['clip_id']+('-repeat' if repeat else ''))
        items.append(item)
        wave.extend([item['clip_id'],arm] for arm in ('hold','half','linear'))
    order.shuffle(wave);assignments+=wave
old.update(clips=items,arms=['hold','half','linear'],assignments=assignments,state_seed=821044163,order_seed=209185616)
(H/'design.json').write_text(json.dumps(old,indent=2)+'\n')
