"""Freeze common +5ms camera phase and four new trajectory families, balanced order."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;d=json.loads((H.parent/'four-stage-row-ready-live-v1/design.json').read_text())
rng=np.random.default_rng(76541329);d['assignments']=[]
for index,src in enumerate(d['clips']):
    name=f'quad{index+1:02d}'
    src.update(clip_id=name,route=name,phase=0,camera_phase_ms=5,scene_seed=int(rng.integers(1000000,2**30)),world_seed=int(rng.integers(1000000,2**30)),seed=int(rng.integers(1000000,2**30)),offsets=[0.,*rng.uniform(-.48,.48,4).tolist()],initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    d['assignments'] += [[name,arm] for arm in (('B-rows','B-partial') if index%2==0 else ('B-partial','B-rows'))]
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
