from pathlib import Path
import numpy as np,sys,json,hashlib
HERE=Path(__file__).resolve().parent
FID=HERE.parents[2];B=FID.parent;RUN=B.parent
src=(RUN/'sharpstep-campaign-20261128/specialist-confirm/register.py').read_text()
gen=src[src.index('profiles ='):src.index('assert not {c[')]
for a,b in [('range(1800)','range(30)'),('94470001','183971001'),('specialist-native','fiducial-scale-confirm')]:
    assert gen.count(a)==1;gen=gen.replace(a,b)
scope=dict(np=np);exec(compile(gen,'balanced_native_families','exec'),scope)
clips=scope['clips']
def read(p):return json.loads(p.read_text())
used={tag['id'] for p in (FID/'captures').glob('*/*/truth.json') for tag in read(p)[0] if tag['id']>=0}
used.update([105,111,118])
codes=sorted(set(range(587))-used);rng=np.random.default_rng(1338041)
perm=rng.permutation(30);assigned=rng.choice(codes,120,replace=False).reshape(30,4)
for i,s in enumerate(clips):
    s['tag_ordinal']=int(perm[i]);s['ids']=assigned[i].tolist()
    s['negative_twin']=bool(perm[i]%10==9)
seeds={u['seed'] for u in clips}
for p in B.rglob('design.json'):
    if p.parent==HERE:continue
    ds=read(p)
    if isinstance(ds,dict):
        assert not {x.get('seed') for x in ds.get('clips',[]) if isinstance(x,dict)}&seeds,p
design=read(B/'restoration-confirm/design.json')
design.update(clips=clips,frame_ids=list(range(38,46)),previous_ids=sorted(used),codes=codes)
text=json.dumps(design,indent=1,allow_nan=False)+'\n';dest=HERE/'design.json'
if dest.exists():assert dest.read_text()==text
else:dest.write_text(text)
