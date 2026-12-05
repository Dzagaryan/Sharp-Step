from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
phase = sys.argv[1]
assert phase in ('dev','confirm')
n = 18 if phase == 'dev' else 36
start = 110063001 if phase == 'dev' else 110069001
rows = []
for i in range(n):
    seed = start+i
    rng = np.random.default_rng(seed)
    v = [round(rng.uniform(lo,hi),5) for lo,hi in ((.22,.55),(-.11,.11),(-.48,.48))]
    t = round(.90+.02*((i*7)%30),2)
    pose = {a:round(rng.uniform(-s,s),5) for a,s in zip(('x','y','yaw'),(.15,.15,.22))}
    for arm in ('policy','hold'):
        family = f'{phase}-{i+1:03}'
        rows.append(dict(family=family,clip_id=family+'-'+arm,branch=arm,surface=('flat','wave','uneven')[i%3],
                         seed=seed,initial_pose=pose,profile='steady twist',fork=t,
                         command_waypoints=[[-2,0,0,0],[.0,0,0,0],[.5,*v],[1.8,*v]]))
target = HERE / phase
target.mkdir(exist_ok=True)
data = dict(sample_hz=200, control_hz=50, warmup_s=2,duration_s=1.8,camera_offset_m=[.15,0,.15],
            observer_transport_ms=0,clips=rows,order=np.random.default_rng(start).permutation([r['clip_id'] for r in rows]).tolist())
for f in HERE.parents[1].rglob('design.json'):
    if HERE in f.parents: continue
    try: spec=json.loads(f.read_text())
    except (ValueError,UnicodeError): continue
    if isinstance(spec,dict):
        assert not {r['seed'] for r in rows}.intersection(v.get('seed') for v in spec.get('clips',[]) if isinstance(v,dict)), f
dest=target/'design.json'
body=json.dumps(data,indent=2)+'\n'
assert not dest.exists() or dest.read_text()==body
dest.write_text(body)
