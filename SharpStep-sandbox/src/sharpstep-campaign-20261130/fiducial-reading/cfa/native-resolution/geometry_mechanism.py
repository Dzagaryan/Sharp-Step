"""Measure contour availability with a changed threshold window on identical old RAW frames."""
from pathlib import Path
import cv2,numpy as np,sys
HERE=Path(__file__).resolve().parent
from scale_control import Reader,ev,read,write
from reader import polygon
from loss_map import qerr
from collections import Counter
cv2.setNumThreads(1)
root=HERE.parent/'captures/dev'
rows={}
for light,ms in ev.LEVELS:
    stats={m:Counter() for m in ['1.5-9','1.5-5','2-9','3-9']}
    individual={m:[] for m in stats}
    for d in sorted(root.glob('*')):
        gt=read(d/'truth.json')
        with np.load(d/'obs.npz') as z:clock=z['centers'];frames=z['raw'+str(light)]
        front=ev.Front('prehead');ops={m:Reader('ordinary',*m.split('-')) for m in stats}
        for j,(raw,t) in enumerate(zip(frames,clock)):
            gray=cv2.cvtColor(front.process(raw,t,light,ms),cv2.COLOR_RGB2GRAY)
            for m,op in ops.items():
                k=op.quick.scale
                src=cv2.resize(gray,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)
                quad,ids,rejected=op.quick.det.detectMarkers(src)
                allq=[(polygon(p)+.5)/k-.5 for p in list(quad)+list(rejected)]
                for tag in gt[j]:
                    if not tag['eligible']:continue
                    ref=polygon(tag['corner']);a=tag['side_px'];band='small' if a<35 else 'large'
                    near=[q for q in allq if np.linalg.norm(q.mean(0)-ref.mean(0))<max(4,a*.22)]
                    err=min([qerr(q,ref) for q in near],default=1e3)
                    accept=bool(ids is not None and tag['id'] in ids.ravel())
                    stats[m][band+'_n']+=1
                    stats[m][band+'_quad2']+=int(err<=2)
                    stats[m][band+'_raw_decode']+=int(accept)
                    individual[m].append([d.name,j,tag['id'],band,bool(err<=2),accept])
    overlap={}
    for m in ['1.5-5','2-9','3-9']:
        a=individual[m];b=individual['1.5-9'];assert all(x[:4]==y[:4] for x,y in zip(a,b))
        overlap[m]=dict(gain_small_quad=sum(x[3]=='small' and x[4] and not y[4] for x,y in zip(a,b)),
                        lost_small_quad=sum(x[3]=='small' and not x[4] and y[4] for x,y in zip(a,b)),
                        gain_large_quad=sum(x[3]=='large' and x[4] and not y[4] for x,y in zip(a,b)),
                        lost_large_quad=sum(x[3]=='large' and not x[4] and y[4] for x,y in zip(a,b)))
    rows[light]=dict(summary=stats,diff=overlap)
write(HERE/'geometry-mechanism.json',rows)
