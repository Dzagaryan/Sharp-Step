from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
OLD=D.parents[2]/'sharpstep-campaign-20261128/specialist-confirm/register.py'
s=OLD.read_text();code=s[s.index('profiles ='):s.index('assert not {c[')]
for a,b in [('range(1800)','range(30)'),('94470001','105149301'),('specialist-native','raw-history-native')]:
 assert code.count(a)==1;code=code.replace(a,b)
scope=dict(np=np);exec(compile(code,'balanced_cohort','exec'),scope);clips=scope['clips']
seeds={c['seed'] for c in clips};scenes={c['scene_seed'] for c in clips}
for p in D.parents[2].rglob('design.json'):
 if D in p.parents:continue
 try:q=json.loads(p.read_text())
 except (ValueError,UnicodeError):continue
 if not isinstance(q,dict):continue
 other=[v for v in q.get('clips',[]) if isinstance(v,dict)]
 assert seeds.isdisjoint(v.get('seed') for v in other) and scenes.isdisjoint(v.get('scene_seed') for v in other),p
spec=json.loads((D.parents[1]/'cfa-independent/design.json').read_text());spec['clips']=clips
txt=json.dumps(spec,indent=1)+'\n';dest=D/'design.json';assert not dest.exists() or dest.read_text()==txt;dest.write_text(txt)
