import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
d=json.loads((H.parent/'four-stage-rates-live-v1/design.json').read_text());base=d['clips'];d['clips']=[]
d['sensor_profiles']={'fast':[[10,20,10],[20,20,20]]}
d.update(source='frozen command MLP versus rich and shared timely fusion in adaptive progressive camera',readout_ms=12)
rng=np.random.default_rng(185619201);arms=['A-MLP','B-gyro','V-gyro','B-shared'];d['assignments']=[]
for j,old in enumerate([0,1,2,3,1,2]):
    rid=f'adapt{j+1:02d}'
    r=dict(base[old],clip_id=rid,paired_start=rid,route=rid,split='prospective-adaptive',phase=1,camera_phase_ms=0,seed=int(rng.integers(1,2**30)),scene_seed=int(rng.integers(1,2**30)),world_seed=int(rng.integers(1,2**30)),offsets=[0.]+rng.uniform(-.48,.48,4).tolist(),initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))))
    d['clips'].append(r)
for j in rng.permutation(6):
    for i in rng.permutation(4):d['assignments'].append([d['clips'][j]['clip_id'],arms[i]])
fields=['seed','scene_seed','world_seed'];fresh={s[k] for s in d['clips'] for k in fields};assert len(fresh)==18
for p in ['four-stage-fixed-phase-live-v1','four-stage-fixed10-confirm-v1','four-stage-command-model-native-v1','four-stage-row-ready-live-v1','four-stage-rates-live-slowall-v1','four-stage-rates-live-v1']:
    old=json.loads((H.parent/p/'design.json').read_text())['clips'];assert not fresh.intersection(s[k] for s in old for k in fields)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
