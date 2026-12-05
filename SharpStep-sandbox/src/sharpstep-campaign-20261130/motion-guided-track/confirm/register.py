from pathlib import Path
import json
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[2]
source=R/'sharpstep-campaign-20261128/specialist-confirm/register.py'
old=source.read_text()
# Exact donor generator and balancing, changing only the independent enrollment and destinations.
for prior,new in [
 ('here = Path(__file__).resolve().parent','here = destination'),
 ('here.parent / "compact-confirm/design.json"','compact_design'),
 ('range(1800)','range(30)'),
 ('94470001 + i','631130001 + i'),
 ('specialist-native-{seed}','motion-guided-native-{seed}'),
 ('prior.pop("looks")','prior.pop("looks")\nprior["frame_ids"]=list(range(38,50))+list(range(98,110))')]:
    assert old.count(prior)==1,prior;old=old.replace(prior,new)
# Verify independence from previously assigned registered designs before native recording.
seeds=set(range(631130001,631130031))
history=[]
for f in R.glob('**/design.json'):
    if D in f.parents:continue
    try:v=json.loads(f.read_text())
    except (ValueError,UnicodeError):continue
    if not isinstance(v,dict):continue
    for c in v.get('clips',[]):
        if isinstance(c,dict) and isinstance(c.get('seed'),int):
            history.append(c['seed'])
assert seeds.isdisjoint(history)
exec(compile(old,str(source),'exec'),dict(destination=D,compact_design=R/'sharpstep-campaign-20261128/compact-confirm/design.json'))
(D/'novelty.json').write_text(json.dumps(dict(previous_seed_entries=len(history),collisions=0,first_seed=min(seeds),last_seed=max(seeds)))+'\n')
