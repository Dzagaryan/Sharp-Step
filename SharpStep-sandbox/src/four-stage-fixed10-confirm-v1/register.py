"""16 independent unseen starting worlds, matched arms, balance terrain and execution order."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'four-stage-fixed-phase-live-v1/design.json').read_text())
base=json.loads((H.parent/'four-stage-rates-live-v1/design.json').read_text())['clips']
rng=np.random.default_rng(614271309)
conditions=np.array([0]*3+[3]*3+[1]*5+[2]*5)
rng.shuffle(conditions)
d['clips']=[]
for j,index in enumerate(conditions):
    key=f'confirm{j+1:02d}'
    spec=dict(base[index],clip_id=key,route=key,paired_start=key,split='preregistered-independent-confirmation',camera_phase_ms=10,phase=0,
              seed=int(rng.integers(1,2**30)),scene_seed=int(rng.integers(1,2**30)),world_seed=int(rng.integers(1,2**30)),offsets=[0.]+rng.uniform(-.48,.48,4).tolist(),
              initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    d['clips'].append(spec)
order=rng.permutation(16);d['assignments']=[]
for n,ix in enumerate(order):
    key=d['clips'][ix]['clip_id']
    for arm in (('B-mid','V-mid') if n%2==0 else ('V-mid','B-mid')):d['assignments'].append([key,arm])
fields=['seed','scene_seed','world_seed'];new=set(s[k] for s in d['clips'] for k in fields)
assert len(new)==48
for source in ['four-stage-fixed-phase-live-v1','four-stage-rates-live-v1','four-stage-rates-live-slowall-v1','four-stage-rates-live-50hz-v1','four-stage-row-deadline-phase-v1','four-stage-row-ready-live-v1']:
    old=json.loads((H.parent/source/'design.json').read_text())['clips']
    assert not new.intersection(s[k] for s in old for k in fields)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
