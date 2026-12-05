"""Назначает все восемь проб до собственного физического вмешательства."""
from pathlib import Path
import json,random
R=Path(__file__).resolve().parent
S=R.parent/'north-star-half-horizon-marker-dev-v1'
d=json.loads((S/'design.json').read_text());d['clips']=[c for c in d['clips'] if not c['repeat']]
uniform=random.Random(711260218);order=random.Random(711260219);d['probes']={};d['admission']={}
clones=[];branches=[]
for c in d['clips']:
    rid=c['clip_id'];key=rid+'-half';a=json.loads((S/'cases'/key/'events.json').read_text())['acts']
    event=next((x['selected'] for x in a if x['trigger'] and x['marker'] is not None and x['selected'] in range(60)),None)
    u=uniform.randrange(60)
    d['probes'][key]=dict(event=event,uniform=u)
    d['admission'][key]={x['tick']:x['released'] for x in a}
    clones.append([rid,'half-clone'])
    if event is not None:branches.extend([rid,'half-e'+q] for q in ('1','2','X'))
    branches.extend([rid,'half-u'+q] for q in ('1','2','X'))
order.shuffle(branches);d['assignments']=clones+branches;d['uniform_seed']=711260218;d['order_seed']=711260219
(R/'design.json').write_text(json.dumps(d,indent=2)+'\n')
