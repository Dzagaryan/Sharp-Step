"""Independent states and balanced paired ordering for frozen hold at center."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'four-stage-row-ready-live-v1/design.json').read_text())
rng=np.random.default_rng(901536786);d['assignments']=[]
orders=[['A-now','A-hold','B-prefix'],['A-hold','B-prefix','A-now'],['B-prefix','A-now','A-hold'],['B-prefix','A-hold','A-now']]
for i,r in enumerate(d['clips']):
    n=f'hold{i+1:02d}'
    r.update(clip_id=n,route=n,phase=0,scene_seed=int(rng.integers(1000000,2**30)),world_seed=int(rng.integers(1000000,2**30)),seed=int(rng.integers(1000000,2**30)),offsets=[0.,*rng.uniform(-.48,.48,4).tolist()],initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    d['assignments'].extend([[n,mode] for mode in orders[i]])
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
