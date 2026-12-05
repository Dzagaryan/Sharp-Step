"""Freeze four untouched seeds and a four-arm balanced launch order."""
from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent;d=json.loads((H.parent/'four-stage-subframe-live-v1/design.json').read_text())
rng=np.random.default_rng(227830497);d['assignments']=[]
arms=['A-old','A-MLP','B-gyro','B-stock'];order=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
for j,r in enumerate(d['clips']):
    n=f'cmdnet{j+1:02d}'
    r.update(clip_id=n,route=n,phase=0,camera_phase_ms=5,scene_seed=int(rng.integers(1000000,2**30)),world_seed=int(rng.integers(1000000,2**30)),seed=int(rng.integers(1000000,2**30)),offsets=[0.,*rng.uniform(-.48,.48,4).tolist()],initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    d['assignments'].extend([[n,arms[a]] for a in order[j]])
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
