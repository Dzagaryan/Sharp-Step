import numpy as np
from paths import H,B,RUN,NEW,read,write
p=RUN/'sharpstep-campaign-20261128/specialist-confirm/register.py';src=p.read_text();code=src[src.index('profiles ='):src.index('assert not {c[')]
for a,b in [('range(1800)','range(30)'),('94470001','109832001'),('specialist-native','fiducial-native')]:
 assert code.count(a)==1;code=code.replace(a,b)
scope=dict(np=np);exec(compile(code,str(p),'exec'),scope);specs=scope['clips']
rng=np.random.default_rng(3493101);permutation=rng.permutation(len(specs))
for i,s in enumerate(specs):s['tag_ordinal']=int(permutation[i])
d=read(B/'restoration-confirm/design.json');d['frame_ids']=list(range(38,46));d['clips']=specs
seeds={u['seed'] for u in specs}
for f in B.rglob('design.json'):
 if NEW in f.parents:continue
 try:other=read(f)
 except Exception:continue
 if isinstance(other,dict):assert not {v.get('seed') for v in other.get('clips',[]) if isinstance(v,dict)}&seeds,f
if (NEW/'design.json').exists():assert read(NEW/'design.json')==d
else:write(NEW/'design.json',d)
