"""Predeclare 12 new physical starts for the single frozen B-gyro configuration."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
parent=H.parent/'four-stage-adaptive-command-slow-live-v1'
d=json.loads((parent/'design.json').read_text())
template=json.loads((H.parent/'four-stage-rates-live-v1/design.json').read_text())['clips']
rng=np.random.default_rng(381056422)
types=np.array([0,0,3,3,1,1,1,1,2,2,2,2]);rng.shuffle(types)
fields=('seed','scene_seed','world_seed')
used=set();files=0
for p in sorted(H.parent.glob('*/design.json')):
    if p.parent==H:continue
    v=json.loads(p.read_text())
    if not isinstance(v,dict) or not isinstance(v.get('clips'),list):continue
    rows=[r for r in v['clips'] if isinstance(r,dict)]
    imported={r[k] for r in rows for k in fields if isinstance(r.get(k),int)}
    if imported:used.update(imported);files+=1
starts=[]
for j,idx in enumerate(types):
    r=template[idx];rid=f'postraw{j+1:02d}'
    unique={}
    for field in fields:
        v=int(rng.integers(1,2**30))
        assert v not in used,(field,v);used.add(v);unique[field]=v
    starts.append(dict(r,clip_id=rid,paired_start=rid,route=rid,split='prospective-post-vs-raw',phase=1,camera_phase_ms=0,**unique,offsets=[0.]+rng.uniform(-.48,.48,4).tolist(),initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015)))))
d.update(clips=starts,assignments=[[starts[i]['clip_id'],'B-gyro'] for i in rng.permutation(12)],source='12 fresh physics paths, unchanged rich adaptive B-gyro; same-exposure optical POST versus RAW')
assert sorted(r['surface'] for r in starts)==['flat']*4+['uneven']*4+['wave']*4
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
(H/'native-seed-check.json').write_text(json.dumps(dict(previous_design_files_with_seeds=files,previous_distinct_seeds=len(used)-36,new_unique=36,overlap=0),indent=2)+'\n')
