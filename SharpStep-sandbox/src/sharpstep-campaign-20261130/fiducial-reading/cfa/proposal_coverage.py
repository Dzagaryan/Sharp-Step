"""GT-only audit of a frozen, label-blind proposal generator, evaluated after projection."""
import importlib.util
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cfa_id_eval',HERE/'evaluate.py')
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
from split import Proposals
from reader import polygon
from loss_map import qerr
from paths import read,write
from collections import Counter
import sys
import hashlib
def main(phase):
    cv2.setNumThreads(1)
    result={};root=HERE/'captures'/phase
    stage=phase+'-split';host=read(HERE/(stage+'-live.json'))
    runs=read(HERE/'receipts'/stage/(host['session']+'-events.json'))['runs']
    for l,ms in ev.LEVELS:
        cnt=Counter()
        for d in sorted(root.glob('*')):
            if not read(d/'complete.json')['available']:continue
            base=ev.Front('prehead');geo=Proposals();gt=read(d/'truth.json')
            rc=next(r for r in runs if r['clip']==d.name and r['light']==l and r['mode']=='split_classic')
            with np.load(d/'obs.npz') as z:frames=z['raw'+str(l)];ts=z['centers']
            for j,(raw,t) in enumerate(zip(frames,ts)):
                gray=cv2.cvtColor(base.process(raw,t,l,ms),cv2.COLOR_RGB2GRAY)
                ps=geo.step(gray);digest=hashlib.sha256()
                for q,age in ps:digest.update(q.tobytes());digest.update(bytes([age]))
                assert digest.hexdigest()==rc['events'][j]['proposal']['sha256']
                for target in gt[j]:
                    if not target['eligible']:continue
                    cnt['eligible']+=1
                    targetq=polygon(target['corner']);limit=max(2,target['side_px']*.12)
                    match=[q for q,age in ps if np.linalg.norm(q.mean(0)-targetq.mean(0))<max(4,target['side_px']*.22)]
                    if not match:continue
                    e=min(qerr(p,targetq) for p in match)
                    cnt['within_size_threshold']+=int(e<=limit);cnt['within_2px']+=int(e<=2)
        result[l]=dict(cnt)
    write(HERE/(phase+'-split-coverage.json'),result)
if __name__=='__main__':main(sys.argv[1])
