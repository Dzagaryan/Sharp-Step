import json,sys,time
from pathlib import Path
import cv2,numpy as np
from point import Consumer
from geometry import Geometry
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text());s=H.parent/'north-star-half-horizon-marker-dev-v1'
cv2.setNumThreads(1);rows={}
for c in d['clips'][:2]:
    rid=c['route'];path=s/'cases'/(rid+'-hold');g=Geometry(d,c,path)
    with np.load(path/'vision/motor-rgb.npz') as z:rgb=z['rgb'];ids=z['frame_id']
    r={}
    for arm in ('lk','affine'):
        times=[];proper=0;w=Consumer(arm=='affine')
        for i,im in zip(ids,rgb,strict=True):
            t=time.perf_counter_ns();row=w.eat(int(i),im);times.append((time.perf_counter_ns()-t)/1e6)
            if row['mode']=='assigned':r['anchor']=g.anchor((i+.5)/30,row['xy'])
            proper+=row['xy'] is not None
        r[arm]=dict(delivered=len(ids),coordinated=proper,p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95,method='higher')))
    rows[rid]=r
passed=any(x['anchor']['qualified'] for x in rows.values()) and all(v['coordinated']>=.8*v['delivered'] and v['p95_ms']<10 for r in rows.values() for arm,v in r.items() if arm!='anchor')
out=dict(passed=bool(passed),routes=rows)
(H/'preflight.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
