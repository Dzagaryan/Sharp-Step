from pathlib import Path
import json,numpy as np
H=Path(__file__).resolve().parent;P=H.parent/'north-star-ready-point-prospective-v1'
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=1,sort_keys=True,allow_nan=False)+'\n')
d=read(P/'design.json');d['clips']=[c for c in d['clips'] if not c['repeat']];assert len(d['clips'])==6
rng=np.random.default_rng(31572098)
pr={};assign=[]
for c in d['clips']:
    rid=c['clip_id'];u=int(rng.integers(0,60))
    rec=read(P/'cases'/(rid+'-ready-affine')/'events.json')['acts'];cand=[]
    for prev,obs in zip(rec,rec[1:]):
        f=obs['selected']
        if f is not None and 1<=f<60 and obs['point']['xy'] is not None:
            cand.append((abs(obs['yaw']-prev['yaw']),-int(f),int(f)))
    e=max(cand)[2] if cand else None
    pr[rid]=dict(random=u,sensitive=e,source_yaw_change=None if not cand else max(cand)[0]);arms=['baseline']
    for f in sorted(set(v for v in (u,e) if v is not None)):arms.extend([f'f{f:02d}-d1',f'f{f:02d}-d2',f'f{f:02d}-skip'])
    assign.extend([[rid,arm] for arm in arms])
rng=np.random.default_rng(8170227);rng.shuffle(assign);d['arms']=['baseline','d1','d2','skip'];d['assignments']=assign;d['probes']=pr
write(H/'design.json',d)
