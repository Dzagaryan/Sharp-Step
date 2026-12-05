import random
from common_clock import ROOT,SOURCE,read,src
import json
d=read(SOURCE/'design.json');d['clips']=[c for c in d['clips'] if c['clip_id'].startswith('anticipate-')]
u=random.Random(14972834);order=random.Random(88172613)
d['probes']={};d['admission']={};clones=[];forks=[]
for c in d['clips']:
    rid=c['clip_id'];uniform=u.randrange(60)
    for policy in ('hold','linear'):
        acts=read(src(rid,policy)/'events.json')['acts']
        event=next((a['selected'] for a in acts if a['trigger'] and 12<=a['selected']<=50),None)
        key=rid+'-'+policy
        d['probes'][key]=dict(event=event,uniform=uniform,sentinel=44 if rid=='anticipate-04' else None)
        d['admission'][key]={a['tick']:a['released'] for a in acts}
        clones.append([rid,policy+'-clone'])
        variants=['u1','uX']
        if event is not None:variants+=['e1','e2','eX','pc']
        if rid=='anticipate-04':variants+=['s1','sX']
        forks.extend([rid,policy+'-'+v] for v in variants)
order.shuffle(forks);d['assignments']=clones+forks;d['uniform_seed']=14972834;d['order_seed']=88172613
(ROOT/'design.json').write_text(json.dumps(d,indent=2)+'\n')
