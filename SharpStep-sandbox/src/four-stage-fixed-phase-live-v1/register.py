import json
from pathlib import Path
import numpy as np
h=Path(__file__).resolve().parent
d=json.loads((h.parent/'four-stage-rates-live-v1/design.json').read_text())
base=d['clips'];d['clips']=[];rng=np.random.default_rng(221185214)
d['sensor_profiles']={'fast':[[200,200,200],[0,0,0]],'mid':[[50,50,50],[0,0,0]]}
for index,(template,speed) in enumerate(zip([0,1,2,3,1,2],[.12,.32,.24,.55,.32,.24])):
    body=f'start{index+1:02d}';s=base[template]
    r=dict(s,split='prospective-phase',phase=0,seed=int(rng.integers(1,2**30)),scene_seed=int(rng.integers(1,2**30)),world_seed=int(rng.integers(1,2**30)),offsets=[0.]+rng.uniform(-.48,.48,4).tolist(),initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))),paired_start=body)
    for phase in [0,5,10]:
        rid=f'{body}-p{phase:02d}';d['clips'].append(dict(r,clip_id=rid,route=rid,camera_phase_ms=phase))
d['assignments']=[]
for j in rng.permutation(6):
    combos=[[q['clip_id'],a] for q in d['clips'] if q['paired_start']==f'start{j+1:02d}' for a in ['A','B-mid','V-mid']]
    d['assignments'].extend(combos[n] for n in rng.permutation(9))
(h/'design.json').write_text(json.dumps(d,indent=2)+'\n')
