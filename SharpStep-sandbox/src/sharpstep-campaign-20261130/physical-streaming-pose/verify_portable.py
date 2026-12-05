"""Frozen short/old physical sequences; portable and research front ends must agree."""
import cv2,numpy as np,json
from pathlib import Path
from schedule_live import ROOT,OLDRES,write
from streams import get_data
from live_pose import LivePose
from portable_pose import LivePose as Portable
cv2.setNumThreads(1)
rows=json.loads((OLDRES/'design.json').read_text())['holdout']
checked=[]
for b,i in [(0,0),(0,1),(0,9),(1,0)]:
    row=next(r for r in rows if r['b']==b and r['i']==i)
    w=get_data('holdout',row)
    for mode in ('raw','late','light','eager'):
        a=LivePose(mode,w['rig']);b1=Portable(mode,w['rig'])
        for j,img in enumerate(w['L'][3:]):
            right=w['R'][j][-1] if j in w['R'] else None
            x=a.push(img,right);y=b1.push(img,right)
        assert x[1]==y[1] and (x[0] is None)==(y[0] is None)
        delta=0 if x[0] is None else float(np.rad2deg((x[0].inv()*y[0]).magnitude()))
        assert delta<1e-9
        checked.append(dict(b=b,i=i,mode=mode,path=x[1],delta=delta))
write(ROOT/'portable-checks.json',checked)
