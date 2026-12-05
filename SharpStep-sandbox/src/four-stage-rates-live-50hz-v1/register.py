"""Eight independent initial worlds; two independently drawn states for each of four terrain/speed settings."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'four-stage-rates-live-v1/design.json').read_text())
rng=np.random.default_rng(1528872649)
base=d['clips'].copy();d['clips']=[]
for j,s in enumerate(base):
    for replicate in (0,1):
        ph=0
        name=f'mid-{2*j+replicate+1:02d}'
        r=dict(s,clip_id=name,route=name,split='prospective-transfer',phase=ph,seed=int(rng.integers(1,2**30)),scene_seed=int(rng.integers(1,2**30)),world_seed=int(rng.integers(1,2**30)),offsets=[0.]+rng.uniform(-.48,.48,4).tolist(),initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
        d['clips'].append(r)
d['sensor_profiles']={'fast':[[200,200,200],[0,0,0]],'mid':[[50,50,50],[0,0,0]]}
arm=['A','B-mid','V-mid']
d['assignments']=[[d['clips'][j]['clip_id'],a] for j in rng.permutation(len(d['clips'])) for a in rng.permutation(arm)]
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
