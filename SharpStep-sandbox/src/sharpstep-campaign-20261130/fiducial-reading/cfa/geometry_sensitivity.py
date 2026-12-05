from pathlib import Path
import cv2,numpy as np,sys,importlib.util,torch
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cfa_id_eval',HERE/'evaluate.py')
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
from split import Proposals
from reader import polygon,unwrap,decode
from loss_map import sample,soft
from paths import read,write
from collections import Counter
cv2.setNumThreads(1);torch.set_num_threads(1)
levels=(0.,.25,.5,.75,1.);result={m:{v:Counter() for v in levels} for m in ['prehead','cfa']}
net=ev.Front('cfa')
for d in sorted((HERE/'captures/dev').glob('*')):
    gt=read(d/'truth.json');geo=Proposals();net.state.reset()
    with np.load(d/'obs.npz') as z:frames=z['raw50'];ts=z['centers']
    for j,(raw,t) in enumerate(zip(frames,ts)):
        color=net.process(raw,t,50,20)
        imgs={'prehead':cv2.cvtColor(net.state.history.average,cv2.COLOR_RGB2GRAY),'cfa':cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)}
        ps=geo.step(imgs['prehead'])
        for it in gt[j]:
            if not it['eligible']:continue
            ref=polygon(it['corner']);ident=it['id']
            near=[np.roll(q,i,axis=0) for q,age in ps for i in range(4)]
            if not near:continue
            errors=[np.linalg.norm(q-ref,axis=1).mean() for q in near];k=int(np.argmin(errors))
            if errors[k]>2:continue
            for v in levels:
                q=ref+v*(near[k]-ref)
                for m,im in imgs.items():
                    c=result[m][v];c['n']+=1
                    cells=unwrap(im,q);hit=decode(cells,2) if cells is not None else None
                    c['valid_border']+=int(cells is not None)
                    c['hard_id_and_orientation']+=int(hit is not None and hit[:2]==(ident,0))
                    c['soft_id']+=int(soft(sample(im,q))==ident)
write(HERE/'geometry-sensitivity.json',result)
