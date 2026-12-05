"""Generate four unopened seed families, paired real sensor branches and frozen factor."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'four-stage-rates-live-v1/design.json').read_text());base=d['clips']
rng=np.random.default_rng(861034710)
d['sensor_profiles']={'fast':[[50,50,50],[0,0,0]]}
d.update(source='rolling-row scheduler native experiment',readout_ms=12,fixed_ms=8)
d['clips']=[];d['assignments']=[]
for i,src in enumerate(base):
    name=f'row{i+1:02d}'
    route=dict(src,clip_id=name,route=name,phase=0,scene_seed=int(rng.integers(1000000,2**30)),world_seed=int(rng.integers(1000000,2**30)),seed=int(rng.integers(1000000,2**30)),offsets=[0.,*rng.uniform(-.48,.48,4).tolist()],initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    d['clips'].append(route)
    d['assignments'].extend([[name,tag] for tag in (['B-late','B-rows'] if i%2 else ['B-rows','B-late'])])
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
