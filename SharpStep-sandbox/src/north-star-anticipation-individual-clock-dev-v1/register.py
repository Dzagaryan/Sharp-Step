from hashlib import sha256
from pathlib import Path
import json,random
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'north-star-moving-target-anticipation-dev-v1'
b=(SRC/'design.json').read_bytes();d=json.loads(b)
seed=int.from_bytes(sha256(b'north-star-anticipation-individual-clock-v1/uniform-frame/2026-11-25'+sha256(b).digest()).digest(),'big')
rng=random.Random(seed)
for s in d['clips']:s['probe']=rng.randrange(60)
jobs=[[s['clip_id'],arm] for s in d['clips'] for arm in ('base','lag1','lag2','omit')]
random.Random(71632308).shuffle(jobs)
d.update(assignments=jobs,frame_rng=str(seed),sampling='one uniform frame per complete primary set 0..59; tail 60..71',reference_angle_scale=276./220.8,
         cutoff_width384_old_px=4.,cutoff_width384_wide_px=3.2,horizon=.3,min_area=25,source_build=SRC.name)
(ROOT/'design.json').write_text(json.dumps(d,indent=2)+'\n')
