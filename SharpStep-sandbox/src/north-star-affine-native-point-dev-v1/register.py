import json,random
from pathlib import Path
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'north-star-half-horizon-marker-dev-v1/design.json').read_text())
prior=[c for c in d['clips'] if not c['repeat'] and c['route'].startswith('anticipate')]
g=random.Random(263386901);order=random.Random(263386902)
extra=[]
for j,base in enumerate(prior,1):
    ws=g.randrange(100_000_000,1_000_000_000);s=random.Random(ws)
    extra.append(dict(base,route=f'fixed-point-new-{j:02}',clip_id=f'fixed-point-new-{j:02}',seed=g.randrange(100_000_000,1_000_000_000),scene_seed=g.randrange(100_000_000,1_000_000_000),world_seed=ws,initial_pose=dict(x=g.uniform(-.12,-.05),y=g.uniform(-.035,.035),yaw=g.uniform(-.025,.025)),offsets=[0.]+[s.uniform(-.48,.48) for _ in range(4)],split='prospective'))
clips=[];run=[]
for rep in (False,True):
    rows=[]
    for c in prior+extra:
        route=c['route'];rid=route+('-repeat' if rep else '');clips.append(dict(c,clip_id=rid,repeat=rep))
        for arm in ('lk','affine'):rows.append([rid,arm])
    order.shuffle(rows);run.extend(rows)
d.update(clips=clips,assignments=run,arms=['lk','affine'],state_seed=263386901,order_seed=263386902)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
