import json,random
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
src=json.loads((R/'north-star-actor-time-marker-native-dev-v1/design.json').read_text())
fit=json.loads((P/'phase-fit.json').read_text());assert fit['pass_gate']
rng=random.Random(416830277);new=[]
for i,r in enumerate(src['clips'][:2],1):
    q=r.copy();ws=rng.randrange(2**30);w=random.Random(ws)
    q.update(clip_id=f'clock-phase-prospect-{i:02}',seed=rng.randrange(10**8,10**9),scene_seed=rng.randrange(10**8,10**9),world_seed=ws,
             initial_pose=dict(x=rng.uniform(-.12,-.05),y=rng.uniform(-.035,.035),yaw=rng.uniform(-.025,.025)),offsets=[0]+[w.uniform(-.48,.48) for _ in range(4)],split='prospective')
    new.append(q)
existing=[]
for p in R.glob('*/design.json'):
    if p.parent==P:continue
    try:
        obj=json.loads(p.read_text())
        for c in obj.get('clips',[]) if isinstance(obj,dict) else []:
            if isinstance(c,dict):existing.append(c)
    except (ValueError,AttributeError):continue
for q in new:
    for k in ('clip_id','seed','scene_seed','world_seed'):
        assert not any(q[k]==c.get(k) for c in existing),(k,q)
arms=['hold0','linear0','holdp','linearp'];jobs=[[r['clip_id'],a] for r in new for a in arms];rng.shuffle(jobs)
src.update(clips=new,arms=arms,assignments=jobs,phase_seconds={'0':0.,'p':fit['selected']['phase_ms']/1000},order_seed=416830277,conditions='fixed GS8, 1000 electrons at 8ms, unchanged absolute smooth target trajectory, actual camera schedule phase')
(P/'design.json').write_text(json.dumps(src,indent=2)+'\n')
