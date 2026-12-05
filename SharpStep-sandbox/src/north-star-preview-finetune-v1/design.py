"""Fix all data allocation, shutter schedules, crop coordinates and network inputs before training."""
import json
import numpy as np
from pathlib import Path

root=Path(__file__).resolve().parent
stand=root.parents[1]
corpus=stand/'runs/go2-gs-corpus-v1'
train=[row for row in json.loads((corpus/'design.json').read_text())['clips'] if row['split']=='train']
assert len(train)==40
seed=913707
rng=np.random.default_rng(seed)
records=[];samples=[]
for spec in train:
    clip=spec['clip_id'];groups=[]
    for b in range(4):
        start=int(rng.integers(13+32*b,30+32*b))
        variant=(b+int(clip))%4
        short=variant in (1,3)
        groups.append(dict(start=start,neutral=variant>=2,shutters=[8,8,2 if short else 8,8,8]))
        for j in range(2,5):
            for k in range(2):
                samples.append(dict(clip=clip,block=b,frame=j,y=int(rng.integers(0,216-56+1)),x=int(rng.integers(0,384-56+1))))
    records.append(dict(clip=clip,seed=spec['seed'],texture_seed=spec['scene_seed'],blocks=groups))
assert len(samples)==960
perm=rng.permutation(len(samples))
hints=rng.permutation(np.repeat(['S','S','issued','zero'],len(samples)//4))
ordered=[dict(samples[int(k)],hint=str(h)) for k,h in zip(perm,hints)]
design=dict(seed=seed,start='go2-gs-restoration-v1/shared.pt',learning_rate=1e-4,final_lr=2e-5,steps=240,batch=4,patch=56,
     light_electrons_at_8ms=1000,n_subframes=24,rgb_history='raw [current,previous,second previous]',cases=records,samples=ordered)
(root/'design.json').write_text(json.dumps(design,indent=1)+'\n')
