from pathlib import Path
import json,numpy as np
here=Path(__file__).resolve().parent
runs=here.parents[3];orig=(runs/'sharpstep-campaign-20261128/specialist-confirm/register.py').read_text()
body=orig[orig.index('profiles ='):orig.index('assert not {c[')]
for a,b in [('range(1800)','range(30)'),('94470001','97742001'),('specialist-native','odometry-native')]:
    assert body.count(a)==1;body=body.replace(a,b)
ctx={'np':np};exec(compile(body,'fixed-native-design','exec'),ctx)
base=json.loads((runs/'sharpstep-campaign-20261128/compact-confirm/design.json').read_text());base['clips']=ctx['clips'];base.pop('looks',None)
base['frame_ids']=list(range(38,50))+list(range(98,110))
seeds={s['seed'] for s in base['clips']}
for p in runs.rglob('design.json'):
    if here in p.parents:continue
    try:d=json.loads(p.read_text())
    except (ValueError,UnicodeDecodeError):continue
    if isinstance(d,dict):assert seeds.isdisjoint({s.get('seed') for s in d.get('clips',[]) if isinstance(s,dict)}),p
content=json.dumps(base,indent=1)+'\n';out=here/'design.json'
assert not out.exists() or out.read_text()==content
out.write_text(content)
