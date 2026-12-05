"""Check face-to-actuator bytes and independently reconstruct two assigned images per run."""
import json,sys,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-rates-live-v1'))
import pixel_audit
pixel_audit.H=H
d=json.loads((H/'design.json').read_text())
pixel_audit.d=d
results={}
for r,a in d['assignments']:
    k=r+'-'+a;case=H/'cases'/k
    while not (case/'finished.txt').exists():time.sleep(2)
    result=pixel_audit.check(r,a)
    events=json.loads((case/'events.json').read_text());motor=events['acts'];frames=events['frames']
    before={c['selected']:c for c in motor if c['selected'] is not None}
    with np.load(case/'wall-clock.npz') as z:epoch=float(z['epoch'])
    assigned=d['primary_frame_ids']
    all_count=[];track_count=[]
    for i in assigned:
        adc,act=frames[i],before.get(i)
        age=float('inf') if act is None else (act['applied_host']-epoch-adc['center_s'])*1000
        all_count.append(age);track_count.append(age if act and act['marker'] is not None else float('inf'))
    p95=lambda x:sorted(x)[int(np.ceil(len(x)*.95))-1]
    num=lambda n:float(n) if np.isfinite(n) else None
    results[k]=dict(optics=result,assigned=len(assigned),selected=sum(np.isfinite(all_count)).item(),marker_used=sum(np.isfinite(track_count)).item(),motor_p95=num(p95(all_count)),marker_to_motor_p95=num(p95(track_count)))
(H/'audit.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
print(len(results))
