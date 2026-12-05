import json,random
from pathlib import Path
H=Path(__file__).resolve().parent;source=H.parent/'north-star-wide-adc-servo-integration-dev-v1'
d=json.loads((source/'design.json').read_text());g=random.Random(9043181);order=random.Random(9043182);clips=[];rows=[]
for j in range(2):
    seed=g.randrange(100000000,1000000000);scene=g.randrange(100000000,1000000000);ws=g.randrange(100000000,1000000000);w=random.Random(ws)
    base=dict(d['clips'][j],seed=seed,scene_seed=scene,world_seed=ws,before=1000,after=1000,switch_s=1.,initial_pose=dict(x=g.uniform(-.12,-.05),y=g.uniform(-.035,.035),yaw=g.uniform(-.025,.025)),offsets=[0.]+[w.uniform(-.48,.48) for _ in range(4)])
    for sign,name in [(1,'L'),(-1,'R')]:
        rid=f'roi-{j+1:02}-{name}'
        c=dict(base,clip_id=rid,route=rid,repeat=False,packets=[dict(seq=k,issue=round(.24+.24*k,2),apply=round(.36+.24*k,2),end=round(.60+.24*k,2),yaw=float(sign*v)) for k,v in enumerate([.65,-.65,.65,0.,-.65,.65,-.65,0.])])
        clips.append(c)
        for arm in ('F','S','P','C'):rows.append([rid,arm])
order.shuffle(rows);d.update(arms=['F','S','P','C'],clips=clips,assignments=rows)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
