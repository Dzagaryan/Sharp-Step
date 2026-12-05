from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
plans={'train':(120,110083001),'validation':(24,110089001),'test':(48,110095001)}
seen=set()
for phase,(n,start) in plans.items():
    rows=[]
    for i in range(n):
        seed=start+i;seen.add(seed)
        rng=np.random.default_rng(seed)
        v=[round(rng.uniform(lo,hi),5) for lo,hi in ((.22,.55),(-.11,.11),(-.48,.48))]
        t=round(.90+.02*((i*7)%30),2)
        pose={a:round(rng.uniform(-s,s),5) for a,s in zip(('x','y','yaw'),(.15,.15,.22))}
        family=f'{phase}-{i+1:03}'
        for arm in ('policy','hold'):
            rows.append(dict(family=family,clip_id=family+'-'+arm,branch=arm,surface=('flat','wave','uneven')[i%3],
                             seed=seed,initial_pose=pose,profile='steady twist',fork=t,
                             command_waypoints=[[-2,0,0,0],[.0,0,0,0],[.5,*v],[1.8,*v]]))
    d=dict(sample_hz=200,control_hz=50,warmup_s=2,duration_s=1.8,camera_offset_m=[.15,0,.15],
           observer_transport_ms=0,clips=rows,order=np.random.default_rng(start).permutation([r['clip_id'] for r in rows]).tolist())
    out=HERE/phase;out.mkdir(exist_ok=True)
    file=out/'design.json';text=json.dumps(d,indent=2)+'\n'
    assert not file.exists() or file.read_text()==text
    file.write_text(text)
for p in HERE.parents[1].rglob('design.json'):
    if HERE in p.parents:continue
    try:s=json.loads(p.read_text())
    except (ValueError,UnicodeError):continue
    if isinstance(s,dict):
        assert seen.isdisjoint(v.get('seed') for v in s.get('clips',[]) if isinstance(v,dict)),p
