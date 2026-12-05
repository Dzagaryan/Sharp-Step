import json,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;d=json.loads((P/'design.json').read_text())
src=P.parent/d['source']/'cases'/('collider-02-'+d['arm'])/'vision'
frames=json.loads((src/'controller.json').read_text())['rows']
yaw=json.loads((src/'task-yaw.json').read_text())['rows']
seen={}
for f in frames:seen.setdefault(math.ceil(f['output_s']*50-1e-8),[]).append(f['frame_id'])
with np.load(src/'frames.npz') as a:has=np.isfinite(a['box_center_x'])
scores=[]
for i in range(10,889):
 if i in d['probes'] or frames[i]['status']!='used' or not has[i:i+10].all():continue
 k=math.ceil(frames[i]['output_s']*50-1e-8);avail=[j for j in seen[k] if j!=i]
 if avail:
  u=frames[max(avail)]['target_u_px'];hold=0 if u is None else np.clip(-2.4*(u-250.)/276.,-.7,.7)
 else:hold=yaw[k-1][1]
 j=k;delta=0.
 while j==k or (j<len(yaw) and j not in seen):
  offset=yaw[j][2];delta+=abs(float(np.float32(np.clip(hold+offset,-1.5,1.5)))-float(np.float32(yaw[j][3])))
  j+=1
 scores.append((delta,i,j-k))
scores.sort(key=lambda z:(-z[0],z[1]))
effect,n,ticks=scores[0];arms=['base','lag1','lag2','omit']
q=dict(d,probes=[n],assignments=[[n,a] for a in arms])
(P/'target-design.json').write_text(json.dumps(q,indent=2)+'\n')
(P/'target-selection.json').write_text(json.dumps(dict(chosen=n,yaw_abs_sum=effect,hold_ticks=ticks,candidates=len(scores)),indent=2)+'\n')
ph=json.loads((P/'physics-119.json').read_text());ph['duration_s']=round(((n+.5)/30+.36)*50+1)/50
(P/f'physics-{n}.json').write_text(json.dumps(ph,indent=2)+'\n')
print(n,effect,ticks)
