import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'four-stage-row-ready-live-v1/design.json').read_text())
candidate=json.loads((H/'budget.json').read_text());assert candidate['native_warranted']
phase=candidate['chosen_phase'];rng=np.random.default_rng(607813604)
base=d['clips'];d['clips']=[];pairs=[]
for i,src in enumerate(base):
    start=f'budget{i+1:02d}'
    r=dict(src,paired_start=start,phase=0,scene_seed=int(rng.integers(1000000,2**30)),world_seed=int(rng.integers(1000000,2**30)),seed=int(rng.integers(1000000,2**30)),offsets=[0.,*rng.uniform(-.48,.48,4).tolist()],initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    group=[]
    for ph in (0,phase):
        rid=f'{start}-p{ph:02d}';d['clips'].append(dict(r,clip_id=rid,route=rid,camera_phase_ms=ph));group.append([rid,'B-rows'])
    pairs.append(group if i%2 else group[::-1])
d['assignments']=[v for i in rng.permutation(4) for v in pairs[i]]
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
