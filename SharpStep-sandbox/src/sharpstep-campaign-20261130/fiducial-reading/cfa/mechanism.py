from pathlib import Path
import importlib.util,sys
import cv2,numpy as np,torch
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cfa_id_eval',HERE/'evaluate.py')
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
from paths import read,write
from reader import polygon,unwrap,decode
from cheap import Quick
from loss_map import sample,soft,qerr
cv2.setNumThreads(1);torch.set_num_threads(2)
out={}; modes=('prehead','cfa','integrated','sharp')
for d in sorted((HERE/'captures/dev').glob('*')):
    truth=read(d/'truth.json');rows={m:[] for m in modes}
    with np.load(d/'obs.npz') as z:
        times=z['centers'];sharp=z['sharp'];integrated=z['integrated50'];raw=z['raw50']
    for m in modes:
        front=ev.Front(m) if m in ('cfa','prehead') else None
        op=Quick('1.5_2_1')
        for j,t in enumerate(times):
            rgb=front.process(raw[j],float(t),50,20) if front else sharp[j] if m=='sharp' else integrated[j]
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            big=cv2.resize(gray,None,fx=op.scale,fy=op.scale,interpolation=cv2.INTER_CUBIC)
            acc,_,rej=op.det.detectMarkers(big)
            quads=[(polygon(q)+.5)/op.scale-.5 for q in list(acc)+list(rej)]
            centers=np.asarray([q.mean(0) for q in quads]).reshape(-1,2)
            for tag in truth[j]:
                if not tag['eligible']:continue
                q=polygon(tag['corner']);ss=tag['side_px'];ident=tag['id']
                nearby=[quads[k] for k in np.flatnonzero(np.linalg.norm(centers-q.mean(0),axis=1)<max(4,ss*.22))]
                quad=bool(nearby) and min(qerr(p,q) for p in nearby)<=max(2,ss*.12)
                cell=unwrap(gray,q);code=decode(cell,2) if cell is not None else None
                mask=np.zeros(gray.shape,np.uint8);cv2.fillConvexPoly(mask,np.rint(q).astype('int32'),1)
                diff=(rgb.astype('f4')-sharp[j])**2
                roi=diff[mask!=0]
                rows[m].append(dict(frame=j,id=ident,side=ss,contrast=tag['contrast'],quad=bool(quad),
                    gt_hard=bool(code is not None and code[:2]==(ident,0)),gt_soft=bool(soft(sample(gray,q))==ident),
                    sse=float(roi.sum(dtype=np.float64)),samples=int(roi.size)))
    out[d.name]=rows
tab={}
for m in modes:
    a=[v for x in out.values() for v in x[m]]
    error=sum(r['sse'] for r in a)
    tab[m]=dict(n=len(a),quad=sum(v['quad'] for v in a),hard=sum(v['gt_hard'] for v in a),
        soft=sum(v['gt_soft'] for v in a),tag_roi_psnr=float(10*np.log10(255**2*sum(v['samples'] for v in a)/error)) if error else None)
write(HERE/'mechanism.json',dict(primary_light=50,summary=tab,individual=out))
