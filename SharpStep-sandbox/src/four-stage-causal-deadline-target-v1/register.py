from pathlib import Path
import json
H=Path(__file__).resolve().parent;R=H.parent
d=json.loads((R/'four-stage-causal-deadline-pilot-v1/design.json').read_text())
x=[]
for route in d['clips']:
    rid=route['clip_id']
    ev=json.loads((R/'four-stage-rates-live-v1/cases'/f'{rid}-A'/'events.json').read_text())['acts']
    for a in ev:
        i=a['selected'];k=a['tick']
        if not (i is not None and 6<=i<=62 and a['marker'] and k>0):continue
        if any(j>i for j in ev[k+1]['released']):continue
        x.append((-abs(a['yaw']-ev[k-1]['yaw']),rid,i,k))
delta,rid,f,k=min(x)
route=next(r for r in d['clips'] if r['clip_id']==rid)
route['probe']=f
d['clips']=[route];d['selection']=dict(candidates=len(x),actual_yaw_delta=abs(delta),original_tick=k)
d['assignments']=[[rid,q] for q in ['clone','lag1','lag2','omit']]
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
