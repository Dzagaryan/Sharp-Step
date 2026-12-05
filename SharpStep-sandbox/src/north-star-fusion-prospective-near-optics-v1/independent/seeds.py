from pathlib import Path
import json
from datetime import datetime
D=Path(__file__).resolve().parent;R=D.parent.parent;N=R/'north-star-fusion-native-confirm-v1'
def read(p):return json.loads(p.read_text())
d=read(N/'design.json');rows=[v for v in d['clips'] if not v['repeat']]
assert len(rows)==12
fields=['seed','scene_seed','world_seed'];candidates={v[k] for v in rows for k in fields}
poses={tuple(v['initial_pose'][k] for k in ['x','y','yaw']) for v in rows}
assert len(candidates)==36 and len(poses)==12
old=set();col=set();angles=set();files=0;prior=[]
cut=(N/'registered-utc.txt').stat().st_mtime_ns
for p in sorted(R.glob('*/design.json')):
    if p.parent==N or p.stat().st_mtime_ns>=cut:continue
    obj=read(p)
    if not isinstance(obj,dict):continue
    families=obj.get('clips',[])
    if not isinstance(families,list):continue
    usable=[x for x in families if isinstance(x,dict) and any(type(x.get(k)) is int for k in fields)]
    if not usable:continue
    prior.append(p.parent.name);files+=1
    for x in usable:
        for k in fields:
            v=x.get(k)
            if type(v) is int:old.add(v)
            if type(v) is int and v in candidates:col.add((p.parent.name,k,v))
        pose=x.get('initial_pose')
        if isinstance(pose,dict) and all(k in pose for k in ['x','y','yaw']):
            vals=tuple(pose[k] for k in ['x','y','yaw'])
            if vals in poses:angles.add((p.parent.name,vals))
out=dict(prior_files=files,prior_unique_seed_values=len(old),new_distinct_seeds=len(candidates),new_distinct_poses=len(poses),
         seed_collisions=sorted(col),pose_collisions=sorted(angles),scanned=prior,selection='direct runs/*/design.json; existing earlier than registration; clips with seed fields')
(D/'seeds.json').write_text(json.dumps(out,sort_keys=True,indent=1)+'\n')
